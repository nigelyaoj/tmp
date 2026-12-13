from __future__ import annotations

import math

import torch


def supervision_mask(accepted, true_dim, model_dim, valid_mask=None, alive_mask=None):
    if accepted.dtype != torch.bool or accepted.ndim != 3:
        raise ValueError("accepted must be boolean [B,T,N]")
    if true_dim.shape != (accepted.shape[0],):
        raise ValueError("Invalid true_dim shape")
    dimensions = torch.arange(model_dim, device=accepted.device)[None] < true_dim[:, None]
    mask = accepted[:, :, :, None] & dimensions[:, None, None, :]
    if alive_mask is not None:
        if alive_mask.shape != accepted.shape or alive_mask.dtype != torch.bool:
            raise ValueError("Invalid alive_mask")
        mask = mask & alive_mask[..., None]
    if valid_mask is not None:
        if valid_mask.shape != accepted.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("Invalid valid_mask")
        mask = mask & valid_mask[:, :, None, None]
    return mask


def accepted_gaussian_terms(prediction, target_delta, accepted, true_dim, valid_mask=None,
                            alive_mask=None):
    """Return a differentiable SUM and its count for exact global normalization."""
    mean = prediction["relative_mean"].float()
    log_var = prediction["relative_log_var"].float()
    if mean.shape != target_delta.shape or mean.shape != log_var.shape:
        raise ValueError("Prediction/target shape mismatch")
    mask = supervision_mask(accepted, true_dim, mean.shape[-1], valid_mask, alive_mask)
    if mask.shape != mean.shape:
        raise ValueError("Acceptance/population shape mismatch")
    with torch.autocast(device_type=mean.device.type, enabled=False):
        # Mask BEFORE arithmetic so rejected/padded invalid values cannot poison
        # either the reduction or its gradient through inf*0 / nan*0.
        target = torch.where(mask, target_delta.float(), 0.0)
        scale = prediction["delta_scale"].float()[:, :, None, :]
        target = target / scale
        safe_mean = torch.where(mask, mean, 0.0)
        safe_log_var = torch.where(mask, log_var, 0.0)
        error2 = (target - safe_mean).square()
        nll = 0.5 * (math.log(2 * math.pi) + safe_log_var
                     + error2 * torch.exp(-safe_log_var))
        nll = torch.where(mask, nll, 0.0)
        count = mask.sum().to(torch.float64)
        numerator = nll.sum()
        metrics = {
            "nll_sum": numerator.detach().double(),
            "coordinate_count": count,
            "relative_error2_sum": torch.where(mask, error2, 0.0).sum().detach().double(),
            "relative_std_sum": torch.where(mask, torch.exp(0.5 * safe_log_var), 0.0)
                .sum().detach().double(),
            "accepted_rows": mask[..., 0].sum().detach().double(),
            "per_generation_nll_sum": nll.detach().sum(dim=(0, 2, 3)).double(),
            "per_generation_count": mask.sum(dim=(0, 2, 3)).double(),
            "per_position_nll_sum": nll.detach().sum(dim=(2, 3)).double(),
            "per_position_count": mask.sum(dim=(2, 3)).double(),
        }
    return numerator, count, metrics
