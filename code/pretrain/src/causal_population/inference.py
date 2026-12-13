from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import ExperimentConfig
from .model import CausalPopulationTransformer
from .precision import configure_precision


def load_policy(checkpoint_path, *, device="cpu"):
    """Load only trusted checkpoints produced by this project's trainer."""
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    if saved.get("format") != "causal_population_checkpoint_v1":
        raise ValueError("Expected a generation-causal checkpoint")
    config = ExperimentConfig.from_dict(saved["config"])
    configure_precision(config.train.amp_dtype)
    model = CausalPopulationTransformer(config.model).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    model.inference_amp_dtype = config.train.amp_dtype
    return model, config


def parent_midpoint(candidate, parent):
    """Repair in boundary-normalized [-1,1] coordinates."""
    return torch.where(candidate < -1, (parent - 1) / 2,
                       torch.where(candidate > 1, (parent + 1) / 2, candidate))


@dataclass
class StepResult:
    """All per-individual arrays use the evaluated slots in slot_indices order."""
    x: torch.Tensor
    y: torch.Tensor
    candidate: torch.Tensor
    candidate_y: torch.Tensor
    accepted: torch.Tensor
    evaluations: int
    slot_indices: torch.Tensor | None = None


class CausalOptimizer:
    """One independent objective/run, with explicit ask -> evaluate -> tell.

    x is a normalized [N,D] population. objective evaluation is external;
    tell() requires float64 fitness for the pending candidates in the same order.
    A new objective must use a new optimizer or reset(), even if shapes match.
    """

    def __init__(self, model, *, seed=0, temperature=1.0, amp_dtype=None):
        if amp_dtype is None:
            amp_dtype = getattr(model, 'inference_amp_dtype', 'float32')
        if temperature <= 0 or amp_dtype not in {"bf16", "float32"}:
            raise ValueError("Invalid inference temperature/precision")
        self.model = model.eval()
        configure_precision(amp_dtype)
        self.device = next(model.parameters()).device
        self.temperature = float(temperature)
        self.amp_dtype = amp_dtype
        self.amp = self.device.type == "cuda" and amp_dtype == "bf16"
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.seed = int(seed)
        self.cache = None
        self.x = self.y = self.pending = None
        self._alive = self._pending_slots = None
        self.evaluations = 0

    @property
    def alive_mask(self):
        """Current fixed-slot mask; changing the returned copy has no effect."""
        return None if self._alive is None else self._alive.clone()

    def reset(self, x, y, *, seed=None, alive_mask=None):
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        y = torch.as_tensor(y, device=self.device)
        c = self.model.config
        if (x.ndim != 2 or x.shape[0] != c.population_size
                or not 1 <= x.shape[1] <= c.model_dim or y.shape != x.shape[:1]):
            raise ValueError("Invalid initial population/fitness shape")
        if y.dtype != torch.float64:
            raise ValueError("Initial fitness must be float64")
        live = (torch.ones_like(y, dtype=torch.bool) if alive_mask is None else
                torch.as_tensor(alive_mask, device=self.device))
        if live.dtype != torch.bool or live.shape != y.shape or int(live.sum()) < 2:
            raise ValueError("Initial alive_mask must select at least two slots")
        if not bool(torch.isfinite(x[live]).all() & torch.isfinite(y[live]).all()):
            raise ValueError("Nonfinite initial state")
        if bool((((x < -1) | (x > 1)) & live[:, None]).any()):
            raise ValueError("Initial x must be normalized to [-1,1]")
        self.x, self.y = x.clone(), y.clone()
        self._alive = live.clone()
        self.cache = self.pending = self._pending_slots = None
        self.evaluations = int(live.sum())
        self.generator.manual_seed(self.seed if seed is None else int(seed))

    @torch.inference_mode()
    def shrink_to(self, size: int):
        """Retain the best live slots after selection. Ties keep the lower slot ID."""
        if self.x is None or self.pending is not None:
            raise RuntimeError("Shrink after reset or after completing tell()")
        slots = torch.where(self._alive)[0]
        if type(size) is not int or not 2 <= size <= slots.numel():
            raise ValueError("New size must be between two and the current live count")
        if size < slots.numel():
            order = torch.argsort(self.y[slots], stable=True)
            self._alive[slots[order[size:]]] = False
        return self.alive_mask

    @torch.inference_mode()
    def ask(self):
        # Different policies may be evaluated sequentially in one process.
        # Reapply our policy so a preceding BF16 model cannot enable TF32 here.
        configure_precision(self.amp_dtype)
        if self.x is None:
            raise RuntimeError("Call reset(initial_population, initial_fitness) first")
        if self.pending is not None:
            raise RuntimeError("tell() must supply real evaluations before another ask()")
        n, d = self.x.shape
        x = torch.zeros((1, 1, n, self.model.config.model_dim), device=self.device)
        x[0, 0, :, :d] = self.x
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            prediction = self.model(
                x, self.y[None, None], torch.tensor([d], device=self.device),
                cache=self.cache, use_cache=True, alive_mask=self._alive[None, None],
            )
        slots = torch.where(self._alive)[0]
        parents = self.x[slots]
        mean = prediction["relative_mean"][0, 0, slots, :d]
        std = torch.exp(0.5 * prediction["relative_log_var"][0, 0, slots, :d])
        noise = torch.randn(mean.shape, device=self.device, generator=self.generator)
        relative_delta = mean + self.temperature * std * noise
        candidate = parents + prediction["delta_scale"][0, 0, None, :d] * relative_delta
        self.last_diagnostics = {
            "boundary_coordinates": int(((candidate < -1) | (candidate > 1)).sum()),
            "coordinates": candidate.numel(),
            "relative_step_rms": float(relative_delta.square().mean().sqrt()),
        }
        self.pending = parent_midpoint(candidate, parents)
        self._pending_slots = slots
        self.cache = prediction["cache"]
        return self.pending.clone()

    @torch.inference_mode()
    def tell(self, candidate_y):
        if self.pending is None:
            raise RuntimeError("ask() must generate candidates before tell()")
        fitness = torch.as_tensor(candidate_y, device=self.device)
        slots = self._pending_slots
        if fitness.dtype != torch.float64 or fitness.shape != slots.shape:
            raise ValueError("Candidate fitness must be float64 [live_count] in ask() order")
        if not bool(torch.isfinite(fitness).all()):
            raise ValueError("Candidate fitness must be finite")
        # Preserve the existing one-to-one minimization selection contract.
        parents, old_y = self.x[slots], self.y[slots]
        accepted = fitness <= old_y
        selected_x = torch.where(accepted[:, None], self.pending, parents)
        selected_y = torch.minimum(fitness, old_y)
        self.x[slots], self.y[slots] = selected_x, selected_y
        self.evaluations += slots.numel()
        result = StepResult(selected_x, selected_y, self.pending.clone(), fitness.clone(),
                            accepted, self.evaluations, slots)
        self.pending = self._pending_slots = None
        return result
