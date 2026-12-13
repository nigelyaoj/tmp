"""Global-token router regularization with gradients scaled for DDP averaging.

Routing depends only on each token's hidden state. The cross-rank statistics
below regularize training; they never feed back into the forward routing gates.
"""
from __future__ import annotations

import math
import torch
import torch.distributed as dist


def detached_router_sums(stats):
    """Pack additive statistics without retaining a microbatch's autograd graph."""
    return torch.cat((stats["prob_sum"].detach().double().flatten(),
                      stats["selected_count"].double().flatten(),
                      stats["z_sum"].detach().double(), stats["token_count"].double()))


def global_router_sums(stats, prefix_sums=None):
    sums = detached_router_sums(stats)
    if prefix_sums is not None:
        sums.add_(prefix_sums)
    if dist.is_initialized():
        dist.all_reduce(sums)
    return sums


def distributed_moe_loss(stats, *, top_k, balance_coefficient, z_coefficient, global_stats=None):
    """Return a globally reported scalar with the correct rank-local gradient.

    selected_count counts selected *slots*, so it is divided by K * tokens.
    The balancing objective is the product of global load and global probability
    means, not the average of rank-local balancing objectives. Only the latter
    probability means (and z sums) require gradients. DDP averages those gradients,
    hence the world-size factor in local_gradient_loss.
    """
    prob = stats["prob_sum"]
    z = stats["z_sum"]
    selected = stats["selected_count"]
    tokens = stats["token_count"]
    layers, experts = prob.shape
    if selected.shape != prob.shape or z.shape != (layers,) or tokens.shape != (layers,):
        raise ValueError("Invalid per-layer router statistics")
    if not 1 <= top_k <= experts:
        raise ValueError("Invalid top-k")
    world = dist.get_world_size() if dist.is_initialized() else 1
    # A single small detached collective per optimizer update for all layers.
    if global_stats is None:
        global_stats = global_router_sums(stats)
    width = layers * experts
    global_prob = global_stats[:width].reshape(layers, experts)
    global_selected = global_stats[width:2*width].reshape(layers, experts)
    global_z = global_stats[2*width:2*width+layers]
    global_tokens = global_stats[2*width+layers:]
    denominator = global_tokens.clamp_min(1)
    load = global_selected / (top_k * denominator[:, None])
    balance = experts * (load * global_prob / denominator[:, None]).sum(-1)
    z_mean = global_z / denominator
    auxiliary = (balance_coefficient * balance + z_coefficient * z_mean).mean()
    local_balance = experts * (
        load.to(prob.dtype) * prob / denominator[:, None].to(prob.dtype)
    ).sum(-1)
    local_z = z / denominator.to(z.dtype)
    local_gradient_loss = world * (
        balance_coefficient * local_balance + z_coefficient * local_z
    ).mean()
    # Equal scalar value on each rank without losing the correctly scaled gradient.
    loss = local_gradient_loss + (auxiliary.to(prob.dtype) - local_gradient_loss.detach())
    load_entropy = -(load * load.clamp_min(1e-30).log()).sum(-1)
    if experts > 1:
        load_entropy = load_entropy / math.log(experts)
    return loss, {
        "moe_aux_loss": auxiliary.detach(),
        "moe_balance": balance.mean().detach(),
        "moe_z": z_mean.mean().detach(),
        "moe_load": load.detach(),
        "moe_load_entropy": load_entropy.mean().detach(),
        "moe_max_load": load.max().detach(),
        "moe_empty_experts": (global_selected == 0).double().sum(-1).mean().detach(),
        "moe_valid_tokens": global_tokens[0].detach(),
    }
