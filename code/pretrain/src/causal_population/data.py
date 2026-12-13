from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections import Counter, OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from bbob_history.manifest import TrajectoryManifest, load_manifest

from .config import ExperimentConfig


def remap_manifest(manifest: TrajectoryManifest, data_root: str | None):
    """Relocate only paths below the explicitly named arti_teacher1_float32 root."""
    if data_root is None:
        return manifest
    root = Path(data_root).resolve()
    runs = []
    for run in manifest.runs:
        parts = Path(run.path).parts
        matches = [i for i, value in enumerate(parts) if value == "arti_teacher1_float32"]
        if len(matches) != 1:
            raise ValueError(f"Cannot unambiguously relocate {run.path}")
        runs.append(replace(run, path=str(root.joinpath(*parts[matches[0] + 1:]))))
    return replace(manifest, runs=tuple(runs))


class FullTrajectoryDataset(Dataset):
    """Strict float32 populations/deltas, bool acceptance, float64 objective data.

    A sample contains S_0..S_(T-1) and delta_0..delta_(T-1). S_T is read only
    for archive validation and NEVER enters the model's input at position T-1.
    """

    def __init__(self, manifest: TrajectoryManifest, config: ExperimentConfig):
        self.config = config
        self.manifest = manifest
        self._archives = OrderedDict()
        c = config
        if manifest.population_size != c.model.population_size:
            raise ValueError("Population size differs from model config")
        for run in manifest.runs:
            if (run.dim not in c.data.dimensions or run.generations != c.data.transitions
                    or run.teacher_name != c.data.teacher):
                raise ValueError(f"Unexpected trajectory metadata: {run}")
        self.dimension_counts = dict(sorted(Counter(r.dim for r in manifest.runs).items()))
        # Root-independent identity for resume and cross-host reproduction.
        digest = hashlib.sha256()
        for run in manifest.runs:
            identity = (run.dim, run.function_id, run.instance_id, run.repeat_id,
                        run.teacher_name, run.generations, run.population_size,
                        Path(run.path).name, run.storage_member)
            digest.update((json.dumps(identity) + "\n").encode())
        self.identity_sha256 = digest.hexdigest()

    @classmethod
    def load(cls, path, config, *, data_root=None, max_trajectories=0):
        manifest = remap_manifest(load_manifest(path), data_root)
        if max_trajectories:
            # Smoke subset covers dimensions rather than taking only initial D10 runs.
            by_dimension = {}
            for run in manifest.runs:
                by_dimension.setdefault(run.dim, []).append(run)
            selected = []
            offset = 0
            while len(selected) < min(max_trajectories, len(manifest.runs)):
                for dim in sorted(by_dimension):
                    if offset < len(by_dimension[dim]):
                        selected.append(by_dimension[dim][offset])
                    if len(selected) == max_trajectories:
                        break
                offset += 1
            manifest = replace(manifest, runs=tuple(selected))
        elif len(manifest.runs) != config.data.expected_runs:
            raise ValueError("Full training run count differs from configured expected_runs")
        dataset = cls(manifest, config)
        if not max_trajectories:
            counts = dataset.dimension_counts
            if set(counts) != set(config.data.dimensions) or len(set(counts.values())) != 1:
                raise ValueError("Full training must have equal trajectory counts per dimension")
        return dataset

    def __len__(self):
        return len(self.manifest.runs)

    def close(self):
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archives"] = OrderedDict()
        return state

    def __del__(self):
        if hasattr(self, "_archives"):
            self.close()

    def _source(self, run):
        if not run.storage_member:
            return run.path
        if run.path not in self._archives:
            self._archives[run.path] = tarfile.open(run.path, "r")
            while len(self._archives) > self.config.data.archive_cache:
                _, archive = self._archives.popitem(last=False)
                archive.close()
        self._archives.move_to_end(run.path)
        member = self._archives[run.path].extractfile(run.storage_member)
        if member is None:
            raise FileNotFoundError(f"{run.path}:{run.storage_member}")
        with member:
            return io.BytesIO(member.read())

    def __getitem__(self, index):
        run = self.manifest.runs[int(index)]
        t, n, d = run.generations, run.population_size, run.dim
        expected = {
            "populations": (np.dtype("float32"), (t + 1, n, d)),
            "transition_delta": (np.dtype("float32"), (t, n, d)),
            "fitnesses": (np.dtype("float64"), (t + 1, n)),
            "moved": (np.dtype("bool"), (t, n)),
        }
        arrays = {}
        with np.load(self._source(run), allow_pickle=False) as raw:
            for key, (dtype, shape) in expected.items():
                if key not in raw:
                    raise ValueError(f"{run.path}: required array {key} is missing")
                a = raw[key]
                if a.dtype != dtype or a.shape != shape:
                    raise ValueError(f"{run.path}:{key}: {a.dtype}/{a.shape}, expected {dtype}/{shape}")
                if not np.isfinite(a).all():
                    raise ValueError(f"{run.path}:{key}: nonfinite values")
                arrays[key] = a
        states = arrays["populations"]
        if states.min() < -1.001 or states.max() > 1.001:
            raise ValueError("Population coordinates must be boundary-normalized to [-1,1]")
        # No delta recomputation, rejection inference, or natural-history truncation.
        width = self.config.model.model_dim
        x = np.zeros((t, n, width), np.float32)
        delta = np.zeros_like(x)
        x[..., :d] = states[:-1]
        delta[..., :d] = arrays["transition_delta"]
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(arrays["fitnesses"][:-1].copy()),
            "delta": torch.from_numpy(delta),
            "accepted": torch.from_numpy(arrays["moved"]),
            "true_dim": torch.tensor(d, dtype=torch.long),
            "run_index": torch.tensor(index, dtype=torch.long),
        }


class ExactTrajectoryBatchSampler(Sampler):
    """One global permutation per epoch; every trajectory appears exactly once.

    Full batches are required deliberately: no duplicate padding and no silent
    dropping. Production 200000 runs / (4 ranks * 4 trajectories) is exact.
    """

    def __init__(self, size, batch_size, *, rank=0, world_size=1, seed=20260922):
        self.size, self.batch_size = int(size), int(batch_size)
        self.rank, self.world_size, self.seed = int(rank), int(world_size), int(seed)
        if self.size < 1 or self.batch_size < 1 or self.world_size < 1:
            raise ValueError("Invalid sampler sizes")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("Invalid sampler rank")
        self.global_batch = self.batch_size * self.world_size
        if self.size % self.global_batch:
            raise ValueError("Run count must be divisible by global trajectory batch size")
        self.epoch, self.start_batch = 0, 0

    @property
    def total_batches(self):
        return self.size // self.global_batch

    def set_epoch(self, epoch, start_batch=0):
        if not 0 <= start_batch <= self.total_batches:
            raise ValueError("Invalid resume batch offset")
        self.epoch, self.start_batch = int(epoch), int(start_batch)

    def __len__(self):
        return self.total_batches - self.start_batch

    def __iter__(self):
        order = np.random.default_rng(self.seed + self.epoch * 1000003).permutation(self.size)
        for batch in range(self.start_batch, self.total_batches):
            start = batch * self.global_batch + self.rank * self.batch_size
            yield order[start:start + self.batch_size].tolist()
