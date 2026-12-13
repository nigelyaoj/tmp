from __future__ import annotations

import torch


def signed_log_fitness(
    y: torch.Tensor,
    *,
    log_scale: float,
    clip: float,
) -> torch.Tensor:
    values = torch.nan_to_num(y.double(), nan=0.0, posinf=1.0e300, neginf=-1.0e300)
    transformed = torch.sign(values) * torch.log1p(values.abs()) / float(log_scale)
    # Only the bounded transform is consumed by the model.  Returning float32
    # preserves the historical public API while avoiding overflow before the
    # logarithm for generated-suite float64 objectives.
    return transformed.clamp(-float(clip), float(clip)).float()


def inverse_signed_log_fitness(
    transformed: torch.Tensor,
    *,
    log_scale: float,
    clip: float,
) -> torch.Tensor:
    values = transformed.float().clamp(-float(clip), float(clip))
    magnitude = torch.expm1(values.abs() * float(log_scale))
    return torch.sign(values) * magnitude


def population_fitness_features(
    y: torch.Tensor,
    *,
    clip: float,
    alive_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return normalized rank and within-population z-score."""

    if y.ndim < 2:
        raise ValueError(f"fitness tensor must have a population axis, got shape={y.shape}")
    # Generated-suite objectives can be far outside float32. Preserve float64
    # until all order/statistical features have been reduced to bounded values.
    statistic_values = torch.nan_to_num(
        y.double(), nan=0.0, posinf=1.0e300, neginf=-1.0e300
    )
    denominator = max(1, y.shape[-1] - 1)
    if alive_mask is None:
        mean = statistic_values.mean(dim=-1, keepdim=True)
        std = statistic_values.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1.0e-12)
        centered = statistic_values - mean
    else:
        if alive_mask.shape != y.shape or alive_mask.dtype != torch.bool:
            raise ValueError("Fitness alive_mask must be boolean and match fitness shape")
        # Keep comparisons in the original units, including ties. Normalize the
        # moments separately so legitimate FP64 objectives near 1e300 stay finite.
        statistic_values = torch.where(alive_mask, statistic_values, 0.0)
        count = alive_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        magnitude = statistic_values.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        normalized = statistic_values / magnitude
        mean = normalized.sum(dim=-1, keepdim=True) / count
        centered = torch.where(alive_mask, normalized - mean, 0.0)
        std = torch.linalg.vector_norm(centered, dim=-1, keepdim=True) / count.double().sqrt()
        std = torch.maximum(std, 1.0e-12 / magnitude)
        denominator = (count - 1).clamp_min(1)
    z_score = (centered / std).clamp(-float(clip), float(clip))
    z_score = torch.nan_to_num(
        z_score,
        nan=0.0,
        posinf=float(clip),
        neginf=-float(clip),
    ).float()

    # Counting strictly better rows gives tied fitnesses the same rank and keeps
    # the feature equivariant under a common population permutation.
    better = statistic_values.unsqueeze(-2) < statistic_values.unsqueeze(-1)
    if alive_mask is not None:
        better = better & alive_mask.unsqueeze(-2)
    rank_norm = better.sum(dim=-1).float() / denominator
    features = torch.stack([rank_norm, z_score], dim=-1)
    return features if alive_mask is None else torch.where(alive_mask[..., None], features, 0.0)
