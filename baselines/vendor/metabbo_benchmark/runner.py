"""Frozen inference-only CappedEnvironment from the original runner."""
from typing import Any
from .problems import BudgetExhausted

class CappedEnvironment:
    """MetaBox environment terminated by real FE, never a generation cap.

    The historical name and constructor are kept for callers. ``max_steps``
    and ``generation_mode`` are metadata only in the strict protocol.
    """

    def __init__(self, problem, optimizer, max_steps: int, generation_mode: str):
        self.problem = problem
        self.optimizer = optimizer
        self.max_steps = max_steps
        self.generation_mode = generation_mode
        self.steps = 0
        self.step_trace: list[dict[str, float | int | str]] = []

    def _record(self, event: str) -> None:
        self.step_trace.append({
            "event": event,
            "optimizer_step": self.steps,
            "fe": self.problem.evaluations,
            "best_so_far_raw": self.problem.best_raw,
        })

    def reset(self):
        if self.problem.evaluations:
            raise RuntimeError("An episode cannot reset an already evaluated objective")
        self.steps = 0
        self.problem.reset()
        try:
            return self.optimizer.init_population(self.problem)
        finally:
            # Include partial initialization/probing if it exhausts the budget.
            if self.problem.evaluations > 0:
                self._record("initialization")

    def step(self, action: Any):
        if isinstance(action, dict) and self.generation_mode == "injected_skip":
            action = dict(action)
            action.pop("skip_step", None)
        before = self.problem.evaluations
        budget = getattr(self.problem, "budget", None)
        if budget is not None and before >= budget:
            raise BudgetExhausted(budget, before, 0)
        self.steps += 1
        try:
            result = self.optimizer.update(action, self.problem)
        finally:
            if self.problem.evaluations > before:
                self._record("optimizer_step")
        if self.problem.evaluations == before:
            raise RuntimeError("Optimizer step made no objective queries before budget exhaustion")
        if budget is not None:
            # Ignore native optimum-based early stops and inaccurate counters.
            result = (*result[:2], self.problem.evaluations >= budget, result[3])
        return result

    def seed(self, seed: int):
        self.optimizer.seed(seed)

    def get_env_attr(self, key: str):
        for owner in (self, self.optimizer, self.problem):
            if hasattr(owner, key):
                return getattr(owner, key)
        return None
