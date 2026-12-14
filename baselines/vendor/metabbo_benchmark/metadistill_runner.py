from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib.resources as resources
import json
import time
from typing import Any

import numpy as np
import torch

from metadistill.settings import DTYPE, configure_device


def _sort_by_fitness(population: torch.Tensor) -> torch.Tensor:
    """Autograd-preserving population sort without eager optimizer imports."""
    indices = torch.argsort(population[..., 0], dim=1)
    return torch.gather(
        population,
        dim=1,
        index=indices.unsqueeze(-1).expand_as(population),
    )


@dataclass(frozen=True)
class MetaDistillRun:
    fes: int
    generations: int
    fe: np.ndarray
    best_raw: np.ndarray
    regret: np.ndarray
    generation_best_raw: np.ndarray
    optimum: float | None
    checkpoint: str
    checkpoint_kind: str
    checkpoint_variant: str
    optimizer_class: str
    num_network_params: int
    torch_device: str
    elapsed_seconds: float
    ssft_enabled: bool
    ssft_interval: int | None
    ssft_adapt_lr: float | None
    ssft_loss_eps: float | None
    ssft_loss_mode: str | None
    ssft_gradient_source: str | None
    ssft_elites_ratio: float | None
    ssft_bp_interval: int | None
    ssft_parameter_updates: int
    ssft_loss: np.ndarray


class MetaDistillProblemAdapter:
    """Expose the upstream MetaDistill problem protocol over BudgetedProblem."""

    def __init__(
        self,
        problem,
        execution_device: str,
        *,
        differentiable: bool = False,
        scalar_fun_bounds: bool = False,
    ) -> None:
        self.problem = problem
        self.dim = int(problem.dim)
        self.useRepaire = True
        self.execution_device = torch.device(execution_device)
        self.differentiable = bool(differentiable)
        if self.differentiable and problem.differentiable_objective is None:
            raise RuntimeError(
                f"{problem} does not expose the differentiable torch objective "
                "required by MetaDistill SSFT"
            )

        lower = np.asarray(problem.lb, dtype=np.float64)
        upper = np.asarray(problem.ub, dtype=np.float64)
        self._lower = torch.as_tensor(
            np.broadcast_to(lower, (self.dim,)).copy(),
            dtype=DTYPE,
            device=self.execution_device,
        )
        self._upper = torch.as_tensor(
            np.broadcast_to(upper, (self.dim,)).copy(),
            dtype=DTYPE,
            device=self.execution_device,
        )
        self.xlb = self._lower
        self.xub = self._upper
        # The upstream LES interface converts these values to Python floats.
        # LDE/LGA support vectors and should receive exact per-axis bounds for
        # mixed-domain suites such as EOPCCV.  In every case calfitness() still
        # applies the exact vector repair before objective evaluation.
        self.fun = (
            {
                "xlb": float(self._lower.min().item()),
                "xub": float(self._upper.max().item()),
            }
            if scalar_fun_bounds
            else {"xlb": self._lower, "xub": self._upper}
        )

    def repaire(self, x: torch.Tensor) -> torch.Tensor:
        lower = self._lower.view(*([1] * (x.ndim - 1)), self.dim)
        upper = self._upper.view(*([1] * (x.ndim - 1)), self.dim)
        midpoint = (lower + upper) / 2.0
        repaired = torch.where(torch.isnan(x), midpoint, x)
        repaired = torch.where(torch.isposinf(repaired), upper, repaired)
        repaired = torch.where(torch.isneginf(repaired), lower, repaired)
        return torch.maximum(torch.minimum(repaired, upper), lower)

    def calfitness(self, x: torch.Tensor):
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(
                f"MetaDistill candidates must have shape (B, N, {self.dim}); "
                f"got {tuple(x.shape)}"
            )
        evaluated_x = self.repaire(x) if self.useRepaire else x
        evaluator = (
            self.problem.eval_differentiable
            if self.differentiable
            else self.problem.eval
        )
        fitness = evaluator(evaluated_x).unsqueeze(-1)
        return torch.cat((fitness, evaluated_x), dim=-1), fitness


def _load_json_resource(path: str) -> dict[str, Any]:
    resource = resources.files("metadistill").joinpath(*path.split("/"))
    with resource.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_checkpoint(checkpoint) -> Any:
    with checkpoint.open("rb") as handle:
        return torch.load(handle, map_location="cpu", weights_only=False)


def _checkpoint_kind(payload: Any) -> str:
    if (
        isinstance(payload, dict)
        and "best_params" in payload
        and torch.is_tensor(payload["best_params"])
        and payload["best_params"].ndim == 1
    ):
        return "flat_best_params"
    return "state_dict"


def _parameter_count(payload: Any, kind: str) -> int:
    if kind == "flat_best_params":
        return int(payload["best_params"].numel())
    if not isinstance(payload, dict):
        return 0
    return int(sum(value.numel() for value in payload.values() if torch.is_tensor(value)))


def _build_optimizer(
    *,
    spec,
    checkpoint,
    dimension: int,
    seed: int,
    execution_device: str,
    needs_grad: bool,
):
    if spec.optimizer_family is None or spec.config_resource is None:
        raise ValueError(f"Incomplete MetaDistill algorithm specification: {spec.name}")

    configure_device(execution_device)
    config = _load_json_resource(spec.config_resource)
    config.update({
        "popsize": int(spec.population_size),
        "problemdim": int(dimension),
        "minimize": True,
        "seed": int(seed),
    })
    payload = _load_checkpoint(checkpoint)
    kind = _checkpoint_kind(payload)
    family = spec.optimizer_family

    if family == "les":
        if kind == "flat_best_params":
            from metadistill.optimizers.les import GradFreeLES

            optimizer = GradFreeLES(config)
            optimizer.update_params(payload["best_params"])
        else:
            from metadistill.optimizers.les import GradBasedLES

            optimizer = GradBasedLES(config)
            optimizer.load_state_dict(payload, strict=True)
    elif family == "lde":
        from metadistill.optimizers.lde import LDE

        optimizer = LDE(config)
        optimizer.load_state_dict(payload, strict=True)
    elif family == "lga":
        if kind == "flat_best_params":
            from metadistill.optimizers.lga import LGA

            optimizer = LGA(config)
            optimizer.update_params(payload["best_params"])
        else:
            from metadistill.optimizers.lga import GradBasedLGA

            optimizer = GradBasedLGA(config)
            optimizer.load_state_dict(payload, strict=True)
    elif family == "pom":
        from metadistill.optimizers.pom import POM

        optimizer = POM(config)
        optimizer.load_state_dict(payload, strict=True)
    else:
        raise ValueError(f"Unsupported MetaDistill optimizer family: {family}")

    if isinstance(optimizer, torch.nn.Module):
        optimizer.to(device=torch.device(execution_device), dtype=DTYPE)
        optimizer.train(mode=needs_grad)
    if hasattr(optimizer, "reset"):
        optimizer.reset()
    if hasattr(optimizer, "set_seed"):
        optimizer.set_seed(seed)
    return optimizer, kind, _parameter_count(payload, kind)


def run_metadistill(
    *,
    problem,
    spec,
    checkpoint,
    seed: int,
    budget: int,
    generation_cap: int,
    requested_device: str,
) -> MetaDistillRun:
    population_size = int(spec.population_size or 0)
    if population_size <= 0:
        raise ValueError(f"{spec.name} requires an explicit positive population size")
    if budget < population_size:
        raise ValueError(
            f"{spec.name} needs at least one full population ({population_size} FE); "
            f"budget is {budget}"
        )
    if generation_cap <= 0:
        raise ValueError("generation_cap must be positive")

    selected_device = configure_device(requested_device)
    ssft_enabled = spec.ssft_interval is not None
    ssft_interval = None if not ssft_enabled else int(spec.ssft_interval)
    if ssft_enabled and (ssft_interval is None or ssft_interval < 1):
        raise ValueError(f"{spec.name} requires SSFT interval j >= 1")
    if ssft_enabled and spec.ssft_adapt_lr <= 0:
        raise ValueError(f"{spec.name} requires positive SSFT adapt_lr")
    if ssft_enabled and spec.ssft_loss_eps <= 0:
        raise ValueError(f"{spec.name} requires positive SSFT loss_eps")
    # The upstream project uses its fitness-improvement loss when f(x) keeps
    # an autograd graph, and the elite-position loss (called ``mu`` in
    # run_neuroevo.py) when f(x) is an opaque black box.
    ssft_loss_mode = None
    if ssft_enabled:
        ssft_loss_mode = (
            "relative_mean_fitness_improvement"
            if problem.differentiable_objective is not None
            else "blackbox_elite_mean_alignment"
        )
    fitness_autograd = ssft_loss_mode == "relative_mean_fitness_improvement"
    if ssft_enabled and not 0.0 < float(spec.ssft_elites_ratio) < 1.0:
        raise ValueError(f"{spec.name} requires 0 < SSFT elites_ratio < 1")
    if ssft_enabled and int(spec.ssft_bp_interval) < 1:
        raise ValueError(f"{spec.name} requires SSFT bp_interval >= 1")
    adapter = MetaDistillProblemAdapter(
        problem,
        str(selected_device),
        differentiable=fitness_autograd,
        scalar_fun_bounds=spec.optimizer_family == "les",
    )
    problem.reset()

    np.random.seed(seed)
    torch.manual_seed(seed)
    if selected_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    lower = adapter._lower.view(1, 1, problem.dim)
    upper = adapter._upper.view(1, 1, problem.dim)
    initial_x = torch.rand(
        (1, population_size, problem.dim),
        dtype=DTYPE,
        device=selected_device,
    ) * (upper - lower) + lower
    population, _ = adapter.calfitness(initial_x)
    if ssft_loss_mode == "blackbox_elite_mean_alignment":
        population = _sort_by_fitness(population)

    # Match the upstream evaluator: optimization randomness is reset after
    # initial-population generation and before constructing/resetting the model.
    torch.manual_seed(seed)
    if selected_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    optimizer, checkpoint_kind, parameter_count = _build_optimizer(
        spec=spec,
        checkpoint=checkpoint,
        dimension=problem.dim,
        seed=seed,
        execution_device=str(selected_device),
        needs_grad=ssft_enabled,
    )

    meta_optimizer = None
    if ssft_enabled:
        if not isinstance(optimizer, torch.nn.Module):
            raise ValueError(f"{spec.name} SSFT requires a torch.nn.Module optimizer")
        trainable = [parameter for parameter in optimizer.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError(f"{spec.name} SSFT found no trainable parameters")
        meta_optimizer = torch.optim.Adam(trainable, lr=float(spec.ssft_adapt_lr))

    fe = [int(problem.evaluations)]
    best_raw = [float(problem.best_raw)]
    generation_best = [float(population[..., 0].min().item())]
    steps = 0
    parameter_updates = 0
    ssft_losses: list[float] = []
    population_history: deque[torch.Tensor] = deque(
        maxlen=1 if ssft_interval is None else ssft_interval
    )
    population_history.append(population.detach().clone())
    n_elites = max(1, int(float(spec.ssft_elites_ratio) * population_size))
    elite_pool = None
    elite_mean_history: deque[torch.Tensor] | None = None
    if ssft_loss_mode == "blackbox_elite_mean_alignment":
        elite_pool = population[:, :n_elites, :].detach().clone()
        elite_mean_history = deque(maxlen=int(ssft_interval))
        elite_mean_history.append(
            elite_pool[0, :, 1:].mean(dim=0).detach().clone()
        )
    started = time.perf_counter()
    while steps < generation_cap and problem.evaluations + population_size <= budget:
        before = int(problem.evaluations)
        if ssft_enabled:
            if fitness_autograd:
                historical_population = population_history[0]
                historical_mean = historical_population[..., 0].reshape(-1).mean()
            output = optimizer(population, adapter)
        else:
            with torch.no_grad():
                output = optimizer(population, adapter)
        next_population = output[0] if isinstance(output, tuple) else output
        consumed = int(problem.evaluations) - before
        if consumed != population_size:
            raise RuntimeError(
                f"{spec.name} consumed {consumed} FE in one update; "
                f"expected exactly {population_size}"
            )
        if next_population.shape != population.shape:
            raise ValueError(
                f"{spec.name} returned population {tuple(next_population.shape)}; "
                f"expected {tuple(population.shape)}"
            )
        if not bool(torch.isfinite(next_population).all()):
            raise FloatingPointError(f"{spec.name} returned NaN/Inf population values")
        if ssft_loss_mode == "blackbox_elite_mean_alignment":
            next_population = _sort_by_fitness(next_population)
            assert elite_pool is not None
            elite_pool = torch.cat(
                [elite_pool, next_population[:, :n_elites, :].detach()], dim=1
            )
            elite_pool = _sort_by_fitness(elite_pool)
            if elite_pool.shape[1] > population_size:
                elite_pool = elite_pool[:, :population_size, :]
        if ssft_enabled:
            loss = None
            if fitness_autograd:
                current_mean = next_population[..., 0].reshape(-1).mean()
                denominator = historical_mean.abs().clamp_min(float(spec.ssft_loss_eps))
                loss = (current_mean - historical_mean) / denominator
            else:
                assert elite_pool is not None
                assert elite_mean_history is not None
                enough_elites = elite_pool.shape[1] >= 0.5 * population_size
                on_bp_step = (steps + 1) % int(spec.ssft_bp_interval) == 0
                if enough_elites and on_bp_step:
                    reference_mean = elite_mean_history[0]
                    current_position_mean = next_population[0, :, 1:].mean(dim=0)
                    denominator = reference_mean.abs().clamp_min(
                        float(spec.ssft_elite_position_eps)
                    )
                    loss = (
                        (current_position_mean - reference_mean) / denominator
                    ).abs().mean()

            if loss is not None:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(
                        f"{spec.name} produced a non-finite SSFT loss"
                    )
                if not loss.requires_grad:
                    raise RuntimeError(
                        f"{spec.name} SSFT {ssft_loss_mode} loss has no gradient"
                    )
                assert meta_optimizer is not None
                meta_optimizer.zero_grad()
                loss.backward()
                meta_optimizer.step()
                parameter_updates += 1
                ssft_losses.append(float(loss.detach().item()))

            # Truncate the graph at every test-time update, matching the
            # official evaluator and avoiding graph growth across generations.
            export_state = getattr(optimizer, "export_state", None)
            import_state = getattr(optimizer, "import_state", None)
            if callable(export_state) and callable(import_state):
                import_state(export_state())
            population = next_population.detach()
        else:
            population = next_population
        population_history.append(population.detach().clone())
        if elite_mean_history is not None:
            elite_mean_history.append(
                population[0, :n_elites, 1:].mean(dim=0).detach().clone()
            )
        steps += 1
        fe.append(int(problem.evaluations))
        best_raw.append(float(problem.best_raw))
        generation_best.append(float(population[..., 0].min().item()))
    elapsed = time.perf_counter() - started

    best_array = np.asarray(best_raw, dtype=np.float64)
    optimum = None if problem.optimum is None else float(problem.optimum)
    regret = (
        np.full(best_array.shape, np.nan, dtype=np.float64)
        if optimum is None
        else best_array - optimum
    )
    return MetaDistillRun(
        fes=int(problem.evaluations),
        generations=steps,
        fe=np.asarray(fe, dtype=np.int64),
        best_raw=best_array,
        regret=regret,
        generation_best_raw=np.asarray(generation_best, dtype=np.float64),
        optimum=optimum,
        checkpoint=str(spec.checkpoint_resource or getattr(checkpoint, "name", checkpoint)),
        checkpoint_kind=checkpoint_kind,
        checkpoint_variant=str(spec.checkpoint_variant),
        optimizer_class=f"{type(optimizer).__module__}.{type(optimizer).__name__}",
        num_network_params=parameter_count,
        torch_device=str(selected_device),
        elapsed_seconds=elapsed,
        ssft_enabled=ssft_enabled,
        ssft_interval=ssft_interval,
        ssft_adapt_lr=(float(spec.ssft_adapt_lr) if ssft_enabled else None),
        ssft_loss_eps=(float(spec.ssft_loss_eps) if fitness_autograd else None),
        ssft_loss_mode=ssft_loss_mode,
        ssft_gradient_source=(
            None
            if not ssft_enabled
            else (
                "torch_native_benchmark_autograd"
                if fitness_autograd
                else "blackbox_fitness_elite_selection_and_candidate_coordinates"
            )
        ),
        ssft_elites_ratio=(
            float(spec.ssft_elites_ratio)
            if ssft_loss_mode == "blackbox_elite_mean_alignment"
            else None
        ),
        ssft_bp_interval=(
            int(spec.ssft_bp_interval)
            if ssft_loss_mode == "blackbox_elite_mean_alignment"
            else None
        ),
        ssft_parameter_updates=parameter_updates,
        ssft_loss=np.asarray(ssft_losses, dtype=np.float64),
    )
