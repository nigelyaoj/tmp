from __future__ import annotations

import re
import io
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


GTDE_FILENAME_RE = re.compile(
    r"^F(?P<function_id>\d+)_I(?P<instance_id>\d+)_R(?P<repeat_id>\d+)_dim(?P<dim>\d+)\.npz$"
)


@dataclass(frozen=True)
class TrajectoryRun:
    path: str
    function_id: int
    instance_id: int
    repeat_id: int
    dim: int
    population_size: int
    generations: int
    storage_member: str = ""
    # Empty for legacy single-teacher DesignX manifests.  Generated-suite
    # manifests retain the teacher identity as metadata so multiple algorithms
    # may legally share the same problem/instance/repeat key.  The teacher name
    # is deliberately not fed to the model: pretraining learns the mixture of
    # teacher transition distributions.
    teacher_name: str = ""

    @property
    def time_steps(self) -> int:
        return self.generations + 1

    def window_count(self, history_length: int) -> int:
        return max(0, self.time_steps - int(history_length))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "TrajectoryRun":
        return cls(
            path=str(raw["path"]),
            function_id=int(raw["function_id"]),
            instance_id=int(raw["instance_id"]),
            repeat_id=int(raw["repeat_id"]),
            dim=int(raw["dim"]),
            population_size=int(raw["population_size"]),
            generations=int(raw["generations"]),
            storage_member=str(raw.get("storage_member", "")),
            teacher_name=str(raw.get("teacher_name", "")),
        )


@dataclass(frozen=True)
class TrajectoryArrays:
    x: np.ndarray
    y: np.ndarray
    moved: np.ndarray | None = None
    fes_by_state: np.ndarray | None = None
    transition_delta: np.ndarray | None = None


def inspect_trajectory(path: str | Path) -> TrajectoryRun:
    trajectory_path = Path(path).resolve()
    match = GTDE_FILENAME_RE.match(trajectory_path.name)
    if match is None:
        raise ValueError(f"Unexpected GTDE trajectory filename: {trajectory_path.name}")

    required = {"fitnesses", "n_generations", "n_pop", "n_dim"}
    with np.load(trajectory_path, allow_pickle=False) as raw:
        missing = sorted(required.difference(raw.files))
        if missing:
            raise ValueError(f"{trajectory_path} is missing required arrays: {missing}")
        population_fields = {
            name for name in ("populations", "populations_diff") if name in raw.files
        }
        if len(population_fields) != 1:
            raise ValueError(
                f"{trajectory_path} must contain exactly one of populations or "
                f"populations_diff; found {sorted(population_fields)}"
            )
        generations = int(np.asarray(raw["n_generations"]).item())
        population_size = int(np.asarray(raw["n_pop"]).item())
        dim = int(np.asarray(raw["n_dim"]).item())

    filename_dim = int(match.group("dim"))
    if dim != filename_dim:
        raise ValueError(
            f"{trajectory_path} declares n_dim={dim}, but its filename declares dim={filename_dim}"
        )
    if generations < 1:
        raise ValueError(f"{trajectory_path} must contain at least one transition")
    if population_size < 2 or dim < 1:
        raise ValueError(
            f"{trajectory_path} has invalid population_size={population_size}, dim={dim}"
        )
    return TrajectoryRun(
        path=str(trajectory_path),
        function_id=int(match.group("function_id")),
        instance_id=int(match.group("instance_id")),
        repeat_id=int(match.group("repeat_id")),
        dim=dim,
        population_size=population_size,
        generations=generations,
    )


def load_trajectory(
    run: TrajectoryRun,
    *,
    archive: tarfile.TarFile | None = None,
) -> TrajectoryArrays:
    path = Path(run.path)
    if run.storage_member:
        owns_archive = archive is None
        opened_archive = archive if archive is not None else tarfile.open(path, mode="r")
        try:
            extracted = opened_archive.extractfile(run.storage_member)
            if extracted is None:
                raise FileNotFoundError(
                    f"Missing member {run.storage_member!r} in trajectory shard {path}"
                )
            payload = extracted.read()
        finally:
            if owns_archive:
                opened_archive.close()
        source: str | Path | io.BytesIO = io.BytesIO(payload)
    else:
        source = path
    with np.load(source, allow_pickle=False) as raw:
        has_absolute = "populations" in raw.files
        has_delta = "populations_diff" in raw.files
        if has_absolute == has_delta:
            present = [
                name for name in ("populations", "populations_diff") if name in raw.files
            ]
            raise ValueError(
                f"{path} must contain exactly one population array; found {present}"
            )
        if has_absolute:
            # The generated-suite compact format has one canonical population
            # representation: absolute normalized float16 states.  Its format
            # identifier defines the semantics, so no population_encoding field
            # is required.
            x = np.asarray(raw["populations"], dtype=np.float32)
            transition_delta = (
                np.asarray(raw["transition_delta"], dtype=np.float32)
                if "transition_delta" in raw.files
                else None
            )
        else:
            # Backward compatibility for the existing DesignX trajectories.
            stored_x = np.asarray(raw["populations_diff"], dtype=np.float32)
            population_encoding = (
                str(np.asarray(raw["population_encoding"]).item())
                if "population_encoding" in raw.files
                # Preserve the legacy loader contract: historical DesignX
                # files named this field populations_diff even when they held
                # absolute states and did not carry an explicit marker.
                else "absolute"
            )
            if population_encoding == "initial_then_delta_float16":
                transition_delta = stored_x[1:].copy()
                x = np.cumsum(stored_x, axis=0, dtype=np.float32)
                x = np.clip(x, -1.0, 1.0)
            elif population_encoding == "absolute":
                x = stored_x
                transition_delta = (
                    np.asarray(raw["transition_delta"], dtype=np.float32)
                    if "transition_delta" in raw.files
                    else None
                )
            else:
                raise ValueError(
                    f"{path} has unsupported population_encoding={population_encoding!r}"
                )
        # Keep raw objective values in float64. Generated functions can exceed
        # float32 by many orders of magnitude; rank/statistical features are
        # reduced safely later and only those features enter the network.
        y = np.asarray(raw["fitnesses"], dtype=np.float64)
        moved = (
            np.asarray(raw["moved"], dtype=np.bool_)
            if "moved" in raw.files
            else None
        )
        fes_by_state = (
            np.asarray(raw["fes_by_state"], dtype=np.int64)
            if "fes_by_state" in raw.files
            else None
        )

    expected_x = (run.time_steps, run.population_size, run.dim)
    expected_y = (run.time_steps, run.population_size)
    if x.shape != expected_x:
        raise ValueError(f"{path} population shape={x.shape}, expected {expected_x}")
    if y.shape != expected_y:
        raise ValueError(f"{path} fitnesses shape={y.shape}, expected {expected_y}")
    if not np.isfinite(x).all():
        raise ValueError(f"{path} population contains non-finite values")
    if not np.isfinite(y).all():
        raise ValueError(f"{path} fitnesses contains non-finite values")
    if moved is not None and moved.shape != (run.time_steps - 1, run.population_size):
        raise ValueError(
            f"{path} moved shape={moved.shape}, expected "
            f"{(run.time_steps - 1, run.population_size)}"
        )
    if fes_by_state is not None:
        if fes_by_state.shape != (run.time_steps,):
            raise ValueError(
                f"{path} fes_by_state shape={fes_by_state.shape}, "
                f"expected {(run.time_steps,)}"
            )
        if bool(np.any(np.diff(fes_by_state) <= 0)):
            raise ValueError(f"{path} fes_by_state must be strictly increasing")
    expected_delta = (run.time_steps - 1, run.population_size, run.dim)
    if transition_delta is not None:
        if transition_delta.shape != expected_delta:
            raise ValueError(
                f"{path} transition_delta shape={transition_delta.shape}, "
                f"expected {expected_delta}"
            )
        if not np.isfinite(transition_delta).all():
            raise ValueError(f"{path} transition_delta contains non-finite values")
    x_min = float(x.min())
    x_max = float(x.max())
    if x_min < -1.001 or x_max > 1.001:
        raise ValueError(
            f"{path} population must be normalized to [-1, 1]; range is [{x_min}, {x_max}]"
        )
    return TrajectoryArrays(
        x=x,
        y=y,
        moved=moved,
        fes_by_state=fes_by_state,
        transition_delta=transition_delta,
    )


def discover_gtde_paths(
    source_root: str | Path,
    *,
    dims: Iterable[int],
) -> list[Path]:
    root = Path(source_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing GTDE trajectory root: {root}")
    paths: list[Path] = []
    for dim in sorted({int(value) for value in dims}):
        search_root = root / f"d{dim}" / "npz" / "gtde"
        if not search_root.is_dir():
            raise FileNotFoundError(f"Missing GTDE dimension directory: {search_root}")
        paths.extend(sorted(search_root.glob("F*/*.npz")))
    clean_paths = [
        path for path in paths if not path.name.startswith("._") and ".tmp-" not in path.name
    ]
    if not clean_paths:
        raise RuntimeError(f"No GTDE trajectory NPZ files found under {root}")
    return clean_paths
