from __future__ import annotations

import math
from functools import partial
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts, CheckpointPolicy

from bbob_history.fitness import population_fitness_features

from .config import ModelConfig
from .moe import TopKMoE


@dataclass(frozen=True)
class GenerationCache:
    """Explicit, detached temporal K/V state for one batch of independent runs.

    Never share it between objectives or reorder individual slots while using it.
    A fresh optimization must start with cache=None. Caches are inference-only.
    """

    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    length: int
    batch_size: int
    population_size: int
    true_dims: tuple[int, ...]
    owner: int
    last_alive: torch.Tensor | None = None


class TemporalAttention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.heads = c.n_heads
        self.head_dim = c.d_model // c.n_heads
        self.dropout = c.dropout
        self.fused_qkv = False
        self.fp32_sdpa = c.temporal_sdpa_fp32
        self.fp32_sdpa_calls = 0
        self.q = nn.Linear(c.d_model, c.d_model)
        self.k = nn.Linear(c.d_model, c.d_model)
        self.v = nn.Linear(c.d_model, c.d_model)
        self.out = nn.Linear(c.d_model, c.d_model)
        self.register_buffer(
            "inv_freq",
            1 / (c.rope_base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)),
            persistent=False,
        )

    def sdpa(self, q, k, v, **kwargs):
        if not self.fp32_sdpa:
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
        # Keep projections/RoPE in the backbone dtype; the complete temporal
        # SDPA forward/backward uses FP32, including cached and packed calls.
        with torch.autocast(device_type=q.device.type, enabled=False):
            out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), **kwargs)
        if out.dtype != torch.float32:
            raise RuntimeError('Temporal SDPA precision policy violated')
        self.fp32_sdpa_calls += 1
        return out.to(q.dtype)

    def rope(self, x: torch.Tensor, start: int, positions=None) -> torch.Tensor:
        # Positions always increase from the beginning of this optimization.
        # Cached keys already contain their own fixed position rotation.
        with torch.autocast(device_type=x.device.type, enabled=False):
            if positions is None:
                pos = torch.arange(start, start + x.shape[-2], device=x.device).float()
                angle = pos[:, None] * self.inv_freq.float()[None, :]
                cos = angle.cos().to(x.dtype)[None, None]
                sin = angle.sin().to(x.dtype)[None, None]
            else:
                angle = positions.float()[..., None] * self.inv_freq.float()
                cos = angle.cos().to(x.dtype)[:, None]
                sin = angle.sin().to(x.dtype)[:, None]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    def forward(self, x, valid_mask, past=None, start=0, packed_mask=None, positions=None,
                slot_mask=None):
        # x: [B*N,T,W]. One temporal stream per stable individual slot.
        rows, length, width = x.shape

        def split(proj):
            return proj(x).reshape(rows, length, self.heads, self.head_dim).transpose(1, 2)

        if self.fused_qkv:
            # Keep checkpoint keys and optimizer parameter identities unchanged.
            # Concatenation is differentiable, including separate Q/K/V biases.
            projected = F.linear(x, torch.cat((self.q.weight, self.k.weight, self.v.weight)),
                                 torch.cat((self.q.bias, self.k.bias, self.v.bias)))
            qs, ks, vs = projected.chunk(3, dim=-1)
            def heads(value):
                return value.reshape(rows, length, self.heads, self.head_dim).transpose(1, 2)
            q = self.rope(heads(qs), start, positions)
            k = self.rope(heads(ks), start, positions)
            v = heads(vs)
        else:
            q = self.rope(split(self.q), start, positions)
            k = self.rope(split(self.k), start, positions)
            v = split(self.v)
        if slot_mask is not None:
            # Store zero K/V for an inactive slot from its retirement onwards.
            # Active cached queries have a continuous live history by construction.
            k = k.masked_fill(~slot_mask[:, None, :, None], 0.0)
            v = v.masked_fill(~slot_mask[:, None, :, None], 0.0)
        if past is not None:
            if past[0].dtype != k.dtype or past[0].device != k.device:
                raise ValueError("Cache precision/device changed; reset the cache")
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        if past is not None:
            # A cached call contains exactly one NEW generation; all keys are
            # past/current. is_causal=True with non-square Q/K would be wrong.
            out = self.sdpa(q, k, v, dropout_p=0.0)
        elif packed_mask is not None:
            out = self.sdpa(
                q, k, v, attn_mask=packed_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        elif valid_mask is None:
            out = self.sdpa(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            allowed = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
            allowed = allowed[None, None] & valid_mask[:, None, None, :]
            out = self.sdpa(
                q, k, v, attn_mask=allowed,
                dropout_p=self.dropout if self.training else 0.0,
            )
        out = out.transpose(1, 2).reshape(rows, length, width)
        return self.out(out), (k, v)


class CausalBlock(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        w = c.d_model
        self.population_norm = nn.LayerNorm(w)
        self.population_attention = nn.MultiheadAttention(
            w, c.n_heads, dropout=c.dropout, batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(w)
        self.temporal_attention = TemporalAttention(c)
        self.ffn_norm = nn.LayerNorm(w)
        self.is_moe = c.moe_num_experts > 0
        self.ffn = (TopKMoE(c) if self.is_moe else
                    nn.Sequential(nn.Linear(w, w * c.ff_multiplier), nn.GELU(),
                                  nn.Dropout(c.dropout), nn.Linear(w * c.ff_multiplier, w)))
        self.population_scale = nn.Parameter(torch.full((w,), c.layer_scale_init))
        self.temporal_scale = nn.Parameter(torch.full((w,), c.layer_scale_init))
        self.ffn_scale = nn.Parameter(torch.full((w,), c.layer_scale_init))
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, h, valid_mask=None, past=None, start=0,
                packed_mask=None, positions=None, collect_moe_stats=False,
                checkpoint_ffn=False, alive_mask=None, stats_group_size=None):
        b, t, n, w = h.shape
        rows = self.population_norm(h).reshape(b * t, n, w)
        padding = None
        slot_mask = None
        if alive_mask is not None:
            padding = ~alive_mask.reshape(b * t, n)
            # Padded generations have no keys. Give softmax one dummy key, then
            # discard every query/output in that generation.
            padding[:, 0] = padding[:, 0] & ~padding.all(dim=1)
            slot_mask = alive_mask.transpose(1, 2).reshape(b * n, t)
        out, _ = self.population_attention(rows, rows, rows, key_padding_mask=padding,
                                           need_weights=False)
        h = h + self.dropout(out.reshape(b, t, n, w) * self.population_scale)
        rows = self.temporal_norm(h).permute(0, 2, 1, 3).reshape(b * n, t, w)
        temporal_valid = (
            valid_mask[:, None, :].expand(b, n, t).reshape(b * n, t)
            if valid_mask is not None else None
        )
        out, kv = self.temporal_attention(rows, temporal_valid if slot_mask is None else slot_mask,
                                          past, start, packed_mask, positions, slot_mask)
        h = h + self.dropout(out.reshape(b, n, t, w).permute(0, 2, 1, 3)
                             * self.temporal_scale)
        def ffn_path(value):
            if self.is_moe:
                stat_options = {} if stats_group_size is None else {"stats_group_size": stats_group_size}
                return self.ffn(self.ffn_norm(value), valid_mask if alive_mask is None else alive_mask,
                                collect_stats=collect_moe_stats, **stat_options)
            return self.ffn(self.ffn_norm(value)), None
        if checkpoint_ffn and self.training and torch.is_grad_enabled():
            ffn_out, moe_stats = checkpoint(ffn_path, h, use_reentrant=False)
        else:
            ffn_out, moe_stats = ffn_path(h)
        h = h + self.dropout(ffn_out * self.ffn_scale)
        if alive_mask is not None:
            h = torch.where(alive_mask[..., None], h, 0.0)
        elif valid_mask is not None:
            h = h * valid_mask[:, :, None, None]
        return h, kv, moe_stats


class CausalPopulationTransformer(nn.Module):
    def __init__(self, config: ModelConfig, *, activation_checkpointing=False,
                 checkpoint_policy='block', temporal_fused_qkv=False):
        super().__init__()
        config.validate()
        self.config = config
        self.activation_checkpointing = bool(activation_checkpointing)
        if checkpoint_policy not in {'block', 'ffn', 'ffn_last1', 'ffn_last2', 'selective_ffn_last2'}:
            raise ValueError('Invalid checkpoint policy')
        self.checkpoint_policy = checkpoint_policy
        w, d = config.d_model, config.model_dim

        def embed(size):
            return nn.Sequential(nn.Linear(size, w), nn.GELU(), nn.LayerNorm(w))

        self.x_embed = embed(d)
        self.relative_embed = embed(d)
        self.geometry_embed = embed(2 * d)
        self.dimension_embed = embed(d)
        self.fitness_embed = embed(2)
        # Consume the legacy initialization draws so removing this branch does
        # not change any shared weights at the same seed.  The temporary table
        # is not registered, optimized, or saved when rank_encoding is "none".
        rank_embed = nn.Embedding(config.population_size, w)
        nn.init.normal_(rank_embed.weight, std=0.02)
        if config.rank_encoding == "lookup":
            self.rank_embed = rank_embed
        del rank_embed
        self.blocks = nn.ModuleList([CausalBlock(config) for _ in range(config.n_layers)])
        for block in self.blocks:
            block.temporal_attention.fused_qkv = bool(temporal_fused_qkv)
        self.final_norm = nn.LayerNorm(w)
        self.mean_head = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, d))
        self.log_var_head = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, d))
        if config.zero_init_mean:
            nn.init.zeros_(self.mean_head[-1].weight)
            nn.init.zeros_(self.mean_head[-1].bias)
        nn.init.zeros_(self.log_var_head[-1].weight)
        ratio = (config.log_var_init - config.log_var_min) / (
            config.log_var_max - config.log_var_min
        )
        nn.init.constant_(self.log_var_head[-1].bias, math.log(ratio / (1 - ratio)))

    def _prepare_alive_mask(self, x, alive, valid, segments, cache):
        previous = None if cache is None else cache.last_alive
        if alive is None:
            return None if previous is None else previous[:, None, :]
        if (x.ndim != 4 or alive.shape != x.shape[:3] or alive.dtype != torch.bool
                or alive.device != x.device or x.shape[2] != self.config.population_size):
            raise ValueError("alive_mask must be boolean [B,T,configured slots] on the input device")
        if valid is not None and (valid.shape != x.shape[:2] or valid.dtype != torch.bool):
            raise ValueError("valid_mask must be boolean [B,T]")
        if segments is not None and segments.shape != x.shape[:2]:
            raise ValueError("segment_ids must have shape [B,T]")
        if previous is not None and bool((alive[:, 0] & ~previous).any()):
            raise ValueError("A retired slot cannot be reactivated in a cached run")
        if bool((alive if valid is None else alive | ~valid[..., None]).all()):
            return None  # Preserve the original all-live computation, including packed padding.
        if valid is not None:
            alive = alive & valid[..., None]
        too_small = alive.sum(dim=-1) < 2
        if bool((too_small if valid is None else too_small & valid).any()):
            raise ValueError("Each valid generation requires at least two live slots")
        revived = alive[:, 1:] & ~alive[:, :-1]
        if segments is not None:
            revived = revived & (segments[:, 1:] == segments[:, :-1])[..., None]
        if bool(revived.any()):
            raise ValueError("A retired slot cannot be reactivated within a trajectory")
        return alive

    def _encode(self, x, y, true_dim, valid_mask, alive_mask=None):
        c = self.config
        if x.ndim != 4 or x.shape[-1] != c.model_dim or x.shape[-2] < 2:
            raise ValueError("x must be [B,T,N,model_dim] with N >= 2")
        if c.rank_encoding == "lookup" and x.shape[-2] != c.population_size:
            raise ValueError("Lookup encoding requires the configured population_size")
        if x.dtype != torch.float32 or y.dtype != torch.float64:
            raise ValueError("Keep population inputs float32 and raw fitness float64")
        b, t, n, d = x.shape
        if b < 1 or t < 1 or y.shape != (b, t, n) or true_dim.shape != (b,):
            raise ValueError("Invalid fitness/dimension/batch shape")
        if true_dim.dtype not in (torch.int32, torch.int64):
            raise ValueError("true_dim must contain integers")
        if bool(((true_dim < 1) | (true_dim > d)).any()):
            raise ValueError("true_dim is out of range")
        if valid_mask is not None:
            if valid_mask.shape != (b, t) or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be boolean [B,T]")
            if not bool(valid_mask[:, 0].all()) or bool(
                (valid_mask[:, 1:] & ~valid_mask[:, :-1]).any()
            ):
                raise ValueError("Only nonempty, right-padded trajectory prefixes are supported")
            x = torch.where(valid_mask[:, :, None, None], x, 0.0)
            y = torch.where(valid_mask[:, :, None], y, 0.0)
        with torch.autocast(device_type=x.device.type, enabled=False):
            dim_mask = torch.arange(d, device=x.device)[None, :] < true_dim[:, None]
            x = torch.where(dim_mask[:, None, None, :], x.float(), 0.0)
            if alive_mask is None:
                center = x.mean(dim=2)
                raw_scale = x.std(dim=2, unbiased=False)
            else:
                live = alive_mask[..., None]
                x = torch.where(live, x, 0.0)
                count = live.sum(dim=2).clamp_min(1).float()
                center = x.sum(dim=2) / count
                centered = torch.where(live, x - center[:, :, None], 0.0)
                raw_scale = torch.linalg.vector_norm(centered, dim=2) / count.sqrt()
            scale = raw_scale.clamp_min(c.relative_scale_floor)
            scale = torch.where(dim_mask[:, None, :], scale, 1.0)
            relative = ((x - center[:, :, None]) / scale[:, :, None]).clamp(
                -c.relative_input_clip, c.relative_input_clip
            )
            geometry = torch.cat((center, scale.log() / 14.0), -1)
            fitness = population_fitness_features(y, clip=c.fitness_clip, alive_mask=alive_mask)
            if c.rank_encoding == "lookup":
                rank = (fitness[..., 0] * (n - 1)).round().long()
        h = (self.x_embed(x) + self.relative_embed(relative)
             + self.geometry_embed(geometry)[:, :, None]
             + self.dimension_embed(dim_mask.float())[:, None, None]
             + self.fitness_embed(fitness))
        if c.rank_encoding == "lookup":
            h = h + self.rank_embed(rank)
        elif not c.moe_num_experts:
            # Preserve the original dense no-rank residual precision under BF16.
            # The existing 171M MoE path is deliberately unchanged.
            h = h.to(dtype=self.fitness_embed[0].weight.dtype)
        if alive_mask is not None:
            h = torch.where(alive_mask[..., None], h, 0.0)
        elif valid_mask is not None:
            h = h * valid_mask[:, :, None, None]
        return h, scale, raw_scale, dim_mask

    def forward(self, x, y, true_dim, *, valid_mask=None, cache=None, use_cache=False,
                segment_ids=None, collect_moe_stats=None, alive_mask=None):
        """Predict every input state's next move; output time length equals input.

        Full training: [B,T,N,D] -> [B,T,N,D].
        Cached inference: prefill any nonempty prefix, then append ONE state per call.
        Optional alive_mask [B,T,N] uses persistent slots. Shrinking is monotone
        within each trajectory; a new packed segment may start with all slots live.
        The returned cache must only be used with the same objective and slot order.
        MoE sufficient statistics are returned during training, or when explicitly
        requested for evaluation. They do not affect routing or prediction values.
        """
        if cache is not None and not use_cache:
            raise ValueError("cache requires use_cache=True")
        if segment_ids is not None and use_cache:
            raise ValueError("Packed independent sequences cannot share an inference cache")
        if use_cache and (self.training or torch.is_grad_enabled()):
            raise ValueError("Cache requires eval() and no_grad()/inference_mode()")
        if use_cache and valid_mask is not None:
            raise ValueError("Cached batches must have equal, unpadded history lengths")
        start = 0
        if cache is not None:
            if (cache.owner != id(self) or cache.batch_size != x.shape[0]
                    or cache.population_size != x.shape[2]
                    or cache.true_dims != tuple(true_dim.tolist())
                    or len(cache.layers) != len(self.blocks)):
                raise ValueError("Cache belongs to a different model or batch")
            if x.shape[1] != 1:
                raise ValueError("A cached call must append exactly one generation")
            start = cache.length
        alive_mask = self._prepare_alive_mask(x, alive_mask, valid_mask, segment_ids, cache)
        h, scale, raw_scale, dim_mask = self._encode(x, y, true_dim, valid_mask, alive_mask)
        packed_mask = positions = None
        if segment_ids is not None:
            b, t, n = x.shape[:3]
            if segment_ids.shape != (b, t) or segment_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("segment_ids must be integer [B,T]")
            valid = torch.ones_like(segment_ids, dtype=torch.bool) if valid_mask is None else valid_mask
            if not bool((segment_ids[:, 0] == 0).all()):
                raise ValueError("Packed segment numbering must start at zero")
            changes = segment_ids[:, 1:] - segment_ids[:, :-1]
            if bool((((changes < 0) | (changes > 1)) & valid[:, 1:]).any()):
                raise ValueError("Packed segment IDs must be contiguous and monotone")
            if bool((segment_ids[~valid] != -1).any()):
                raise ValueError("Padding segment IDs must be -1")
            index = torch.arange(t, device=x.device)[None].expand(b, t)
            begins = torch.cat((torch.ones((b, 1), device=x.device, dtype=torch.bool),
                                segment_ids[:, 1:] != segment_ids[:, :-1]), dim=1)
            starts = torch.where(begins, index, 0).cummax(dim=1).values
            positions = torch.where(valid, index - starts, 0)
            positions = positions[:, None].expand(b, n, t).reshape(b * n, t)
            same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
            causal = torch.ones((t, t), dtype=torch.bool, device=x.device).tril()
            allowed = same_segment & causal & valid[:, None, :]
            packed_mask = allowed[:, None].repeat_interleave(n, dim=0)
            if alive_mask is not None:
                live_keys = alive_mask.transpose(1, 2).reshape(b * n, t)
                packed_mask = packed_mask & live_keys[:, None, None, :]
        states = []
        routing_stats = []
        if collect_moe_stats is None:
            collect_moe_stats = self.training
        for i, block in enumerate(self.blocks):
            checkpoint_block = (self.checkpoint_policy in {'block', 'selective_ffn_last2'} or
                                (self.checkpoint_policy == 'ffn_last1' and i < len(self.blocks)-1) or
                                (self.checkpoint_policy == 'ffn_last2' and i < len(self.blocks)-2))
            if (self.activation_checkpointing and checkpoint_block
                    and self.training and torch.is_grad_enabled()):
                def run_block(z, layer=block):
                    out, _, stats = layer(z, valid_mask, packed_mask=packed_mask,
                                          positions=positions,
                                          collect_moe_stats=collect_moe_stats, alive_mask=alive_mask)
                    return out, stats

                context = {}
                if self.checkpoint_policy == 'selective_ffn_last2' and i >= len(self.blocks)-2:
                    width, hidden = self.config.d_model, self.config.d_model*self.config.ff_multiplier
                    def save_expert_mm(ctx, op, *args, _width=width, _hidden=hidden, **kwargs):
                        if (op == torch.ops.aten.addmm.default and len(args) >= 3
                                and tuple(args[2].shape) in {(_width,_hidden),(_hidden,_width)}):
                            return CheckpointPolicy.MUST_SAVE
                        return CheckpointPolicy.PREFER_RECOMPUTE
                    context['context_fn'] = partial(create_selective_checkpoint_contexts, save_expert_mm)
                h, stats = checkpoint(run_block, h, use_reentrant=False, **context)
            else:
                h, kv, stats = block(
                    h, valid_mask, cache.layers[i] if cache is not None else None,
                    start, packed_mask, positions, collect_moe_stats,
                    checkpoint_ffn=self.activation_checkpointing and not checkpoint_block,
                    alive_mask=alive_mask,
                )
                if use_cache:
                    states.append((kv[0].detach(), kv[1].detach()))
            if stats is not None:
                routing_stats.append(stats)
        h = self.final_norm(h)
        relative_mean = self.mean_head(h).float()
        log_var_ratio = torch.sigmoid(self.log_var_head(h).float())
        relative_log_var = self.config.log_var_min + (
            self.config.log_var_max - self.config.log_var_min
        ) * log_var_ratio
        coordinate_mask = dim_mask[:, None, None, :]
        if valid_mask is not None:
            coordinate_mask = coordinate_mask & valid_mask[:, :, None, None]
        if alive_mask is not None:
            coordinate_mask = coordinate_mask & alive_mask[..., None]
        relative_mean = relative_mean * coordinate_mask
        relative_log_var = relative_log_var * coordinate_mask
        prediction = {
            "relative_mean": relative_mean,
            "relative_log_var": relative_log_var,
            "delta_scale": scale,
            "population_scale_raw": raw_scale,
            "pred_delta_mean": relative_mean * scale[:, :, None],
            "pred_delta_log_var": (
                relative_log_var + 2 * scale[:, :, None].log()
            ) * coordinate_mask,
        }
        if routing_stats:
            prediction["moe_stats"] = {
                key: torch.stack([stats[key] for stats in routing_stats], dim=0)
                for key in routing_stats[0]
            }
        if use_cache:
            prediction["cache"] = GenerationCache(
                tuple(states), start + x.shape[1], x.shape[0], x.shape[2],
                tuple(true_dim.tolist()), id(self),
                None if alive_mask is None else alive_mask[:, -1].detach().clone(),
            )
        return prediction
