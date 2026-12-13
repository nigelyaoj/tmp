"""Dropless, token-local Top-K experts with functional routing statistics.

No distributed communication or loss normalization occurs here. The trainer
combines sufficient statistics across ranks and layers; packed padding never
enters either expert dispatch or those statistics.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class TopKMoE(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        if config.moe_num_experts < 1:
            raise ValueError("TopKMoE requires at least one expert")
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.packed_dispatch = config.moe_packed_dispatch
        self.packed_dispatch_calls = 0
        width = config.d_model
        hidden = width * config.ff_multiplier
        self.router = nn.Linear(width, self.num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                          nn.Dropout(config.dropout), nn.Linear(hidden, width))
            for _ in range(self.num_experts)
        ])

    def forward(self, h, valid_mask=None, *, collect_stats=True, stats_group_size=None):
        if h.ndim != 4:
            raise ValueError("MoE inputs must have shape [B,T,N,W]")
        b, t, n, width = h.shape
        flat = h.reshape(-1, width)
        if valid_mask is not None:
            if valid_mask.shape == (b, t):
                valid_mask = valid_mask[..., None].expand(b, t, n)
            if valid_mask.shape != (b, t, n) or valid_mask.dtype != torch.bool:
                raise ValueError("MoE validity must be boolean [B,T] or [B,T,N]")
            valid_indices = torch.where(valid_mask.reshape(-1))[0]
            tokens = flat.index_select(0, valid_indices)
        else:
            valid_indices = None
            tokens = flat

        # Router logits and probability statistics stay FP32 under autocast.
        # Stable sorting fixes tie-breaking by expert index, including empty or
        # identical router initializations. Routing depends only on this token.
        with torch.autocast(device_type=h.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.router.weight.float())
            selected = torch.argsort(logits, dim=-1, descending=True,
                                     stable=True)[:, :self.top_k]
            weights = logits.gather(1, selected).softmax(dim=-1)
            grouped = collect_stats and stats_group_size is not None
            if grouped:
                # RL averages a separate balancing loss for each independent
                # objective (one group of branches), excluding retired slots.
                if stats_group_size < 1 or b % stats_group_size:
                    raise ValueError("Routing statistic groups must partition the batch")
                groups = b // stats_group_size
                per_group = stats_group_size * t * n
                if valid_indices is None:
                    group_id = torch.arange(groups, device=h.device).repeat_interleave(per_group)
                    prob_sum = logits.softmax(-1).view(groups, per_group, -1).sum(1)
                    z_sum = logits.logsumexp(-1).square().view(groups, per_group).sum(1)
                    count = torch.full((groups,), per_group, device=h.device, dtype=torch.long)
                else:
                    group_id = valid_indices // per_group
                    # Reinsert the compressed live-token rows before reduction.
                    prob = logits.new_zeros((b*t*n, self.num_experts))
                    prob = prob.index_copy(0, valid_indices, logits.softmax(-1))
                    prob_sum = prob.view(groups, per_group, -1).sum(1)
                    z = logits.new_zeros(b*t*n).index_copy(0, valid_indices, logits.logsumexp(-1).square())
                    z_sum = z.view(groups, per_group).sum(1)
                    count = torch.bincount(group_id, minlength=groups)
                group_routes = selected + group_id[:, None] * self.num_experts
                group_counts = torch.bincount(group_routes.flatten(), minlength=groups*self.num_experts)
                stats = dict(prob_sum=prob_sum, selected_count=group_counts.view(groups, -1),
                             z_sum=z_sum, token_count=count)
            elif collect_stats:
                stats = {
                    "prob_sum": logits.softmax(dim=-1).sum(dim=0),
                    "selected_count": torch.bincount(
                        selected.reshape(-1), minlength=self.num_experts,
                    ).detach(),
                    "z_sum": logits.logsumexp(dim=-1).square().sum(),
                    "token_count": torch.tensor(tokens.shape[0], device=h.device,
                                                dtype=torch.int64),
                }
            else:
                stats = None

        # Group all assignments once. Stable ordering retains the exact
        # token/slot order of torch.where(selected == expert_index), including
        # empty experts. Only the E counts cross to the CPU, rather than one
        # dynamically sized CUDA nonzero synchronization per expert.
        assignment_order = torch.argsort(selected.reshape(-1), stable=True)
        if grouped:
            counts = stats["selected_count"].sum(0)
        else:
            counts = (stats["selected_count"] if stats is not None else
                      torch.bincount(selected.reshape(-1), minlength=self.num_experts))
        expert_sizes = counts.tolist()
        expert_inputs = None
        if (self.packed_dispatch and tokens.is_cuda
                and torch.is_autocast_enabled('cuda')
                and torch.get_autocast_dtype('cuda') == torch.bfloat16):
            from .packed_dispatch import dispatch
            expert_inputs = dispatch(tokens, assignment_order, selected).split(expert_sizes, dim=0)
            self.packed_dispatch_calls += 1
        combined = torch.zeros_like(tokens)
        offset = 0
        for expert_index, expert in enumerate(self.experts):
            assignment = assignment_order[offset:offset + expert_sizes[expert_index]]
            offset += expert_sizes[expert_index]
            token_index = torch.div(assignment, self.top_k, rounding_mode="floor")
            slot_index = assignment.remainder(self.top_k)
            # Calling an unused expert on an empty tensor is deliberate. Its
            # parameters remain in the autograd graph with exact zero gradients,
            # so standard DDP works without find_unused_parameters=True.
            value = expert(expert_inputs[expert_index] if expert_inputs is not None
                           else tokens.index_select(0, token_index))
            gate = weights[token_index, slot_index, None].to(value.dtype)
            # Every token selects an expert at most once. Each call therefore
            # writes unique rows, and experts accumulate in their original
            # order. Mutating this fresh accumulator avoids an entire token
            # tensor clone per expert without changing summation or RNG order.
            combined.index_add_(0, token_index, (value * gate).to(tokens.dtype))

        if valid_indices is None:
            output = combined
        else:
            output = torch.zeros_like(flat).index_add_(0, valid_indices, combined)
        return output.reshape(b, t, n, width), stats
