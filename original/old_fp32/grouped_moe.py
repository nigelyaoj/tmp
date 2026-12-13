"""Batch independent tasks while preserving per-task four-branch MoE auxiliary loss."""
from __future__ import annotations

import types
import torch
from torch.nn import functional as F


def dispatch(self, h, valid_mask=None, *, collect_stats=True):
    if valid_mask is not None:
        return self._original_exact_dispatch(h, valid_mask, collect_stats=collect_stats)
    flat = h.reshape(-1, h.shape[-1])
    with torch.autocast(device_type=h.device.type, enabled=False):
        logits = F.linear(flat.float(), self.router.weight.float())
        selected = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :self.top_k]
        weights = logits.gather(1, selected).softmax(dim=-1)
        # searchsorted on the grouped assignments has a fixed-size output. Its
        # counts are exact integers with no gradient in the original operation.
        routes, order = torch.sort(selected.reshape(-1), stable=True)
        ends = torch.searchsorted(routes, self._expert_starts)
        sizes = ends[1:] - ends[:-1]
        if collect_stats:
            groups = h.shape[0] // 4
            if groups < 1 or h.shape[0] % 4:
                raise ValueError('Expected task-major groups of four branches')
            tokens_per_group = len(flat) // groups
            probabilities = logits.softmax(dim=-1).reshape(groups, tokens_per_group, self.num_experts)
            group_ids = torch.arange(groups, device=h.device).repeat_interleave(tokens_per_group*self.top_k)
            grouped_counts = torch.bincount(
                selected.reshape(-1) + group_ids*self.num_experts,
                minlength=groups*self.num_experts).reshape(groups, self.num_experts)
            stats = dict(prob_sum=probabilities.sum(dim=1), selected_count=grouped_counts,
                         z_sum=logits.logsumexp(dim=-1).square().reshape(groups, tokens_per_group).sum(dim=1),
                         token_count=torch.tensor(tokens_per_group, device=h.device, dtype=torch.long))
        else:
            stats = None
    token_index = order.div(self.top_k,rounding_mode='floor')
    slot_index = order.remainder(self.top_k)
    # Frozen/no-gradient dispatch can gather once. For the trainable actor keep
    # per-expert index_select backward and its original accumulation ordering.
    frozen = not torch.is_grad_enabled() or not self.router.weight.requires_grad
    if frozen:
        grouped_input = flat.index_select(0, token_index)
        grouped_gate = weights[token_index, slot_index, None]
    offsets = ends.tolist()
    combined = torch.zeros_like(flat)
    for expert, start, end in zip(self.experts, offsets, offsets[1:]):
        idx = token_index[start:end]
        if frozen:
            if end == start:
                continue
            x, gate = grouped_input[start:end], grouped_gate[start:end]
        else:
            x, gate = flat.index_select(0,idx), weights[idx, slot_index[start:end], None]
        value = expert(x)
        combined.index_add_(0, idx, (value * gate.to(value.dtype)).to(flat.dtype))
    return combined.view_as(h), stats


def install_dispatch(model):
    for block in model.blocks:
        moe=block.ffn
        if hasattr(moe,'_original_exact_dispatch'):
            continue
        moe._original_exact_dispatch=moe.forward
        moe._expert_starts=torch.arange(moe.num_experts+1,device=moe.router.weight.device)
        moe.forward=types.MethodType(dispatch,moe)


def restore_dispatch(model):
    for block in model.blocks:
        moe=block.ffn
        if hasattr(moe,'_original_exact_dispatch'):
            moe.forward=moe._original_exact_dispatch
            del moe._original_exact_dispatch,moe._expert_starts
