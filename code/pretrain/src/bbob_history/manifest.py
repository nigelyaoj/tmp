from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .trajectory import TrajectoryRun


MANIFEST_FORMAT = "bbob_history_manifest_v2_multi_teacher"
LEGACY_MANIFEST_FORMATS = frozenset({"bbob_history_manifest_v1"})


@dataclass(frozen=True)
class TrajectoryManifest:
    split: str
    history_length: int
    population_size: int
    runs: tuple[TrajectoryRun, ...]

    @property
    def num_windows(self) -> int:
        return sum(run.window_count(self.history_length) for run in self.runs)

    @property
    def teacher_names(self) -> tuple[str, ...]:
        return tuple(sorted({run.teacher_name for run in self.runs if run.teacher_name}))

    def validate(self) -> None:
        if not self.split:
            raise ValueError("manifest split must be non-empty")
        if self.history_length < 1:
            raise ValueError("manifest history_length must be >= 1")
        if self.population_size < 2:
            raise ValueError("manifest population_size must be >= 2")
        if not self.runs:
            raise ValueError(f"{self.split} manifest contains no runs")
        seen: set[tuple[int, int, int, int, str]] = set()
        for run in self.runs:
            key = (
                run.dim,
                run.function_id,
                run.instance_id,
                run.repeat_id,
                run.teacher_name,
            )
            if key in seen:
                raise ValueError(f"duplicate run in {self.split} manifest: {key}")
            seen.add(key)
            if run.population_size != self.population_size:
                raise ValueError(
                    f"run {key} has population_size={run.population_size}; "
                    f"manifest expects {self.population_size}"
                )
            if run.window_count(self.history_length) < 1:
                raise ValueError(
                    f"run {key} has {run.time_steps} time steps, which cannot form a "
                    f"history_length={self.history_length} next-generation sample"
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "format": MANIFEST_FORMAT,
            "split": self.split,
            "history_length": self.history_length,
            "population_size": self.population_size,
            "num_runs": len(self.runs),
            "num_windows": self.num_windows,
            "teacher_names": list(self.teacher_names),
            "runs": [run.to_dict() for run in self.runs],
        }


def make_manifest(
    *,
    split: str,
    history_length: int,
    population_size: int,
    runs: Iterable[TrajectoryRun],
) -> TrajectoryManifest:
    ordered_runs = tuple(
        sorted(
            runs,
            key=lambda run: (
                run.dim,
                run.function_id,
                run.instance_id,
                run.repeat_id,
                run.teacher_name,
            ),
        )
    )
    manifest = TrajectoryManifest(
        split=split,
        history_length=int(history_length),
        population_size=int(population_size),
        runs=ordered_runs,
    )
    manifest.validate()
    return manifest


def write_manifest(path: str | Path, manifest: TrajectoryManifest) -> None:
    manifest.validate()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_manifest(path: str | Path) -> TrajectoryManifest:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing trajectory manifest: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed_format = raw.get("format")
    if observed_format != MANIFEST_FORMAT and observed_format not in LEGACY_MANIFEST_FORMATS:
        raise ValueError(
            f"{manifest_path} format={observed_format!r}; expected {MANIFEST_FORMAT!r} "
            f"or one of {sorted(LEGACY_MANIFEST_FORMATS)}"
        )
    manifest = TrajectoryManifest(
        split=str(raw["split"]),
        history_length=int(raw["history_length"]),
        population_size=int(raw["population_size"]),
        runs=tuple(TrajectoryRun.from_dict(item) for item in raw["runs"]),
    )
    manifest.validate()
    declared_windows = int(raw.get("num_windows", manifest.num_windows))
    if declared_windows != manifest.num_windows:
        raise ValueError(
            f"{manifest_path} declares num_windows={declared_windows}, "
            f"but its runs define {manifest.num_windows}"
        )
    return manifest
