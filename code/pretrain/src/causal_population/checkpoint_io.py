"""Atomic checkpoints with storage-aware capacity checks and bounded resume retention."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil

import torch


def tensor_storage_bytes(payload):
    """Count serialized tensor storage, once for aliases, without copying tensors.

    torch.save preserves storage sharing and serializes a view's whole storage.
    Metadata/NumPy RNG bytes are covered by the separate safety allowance.
    Meta tensors are supported for allocation-free capacity estimates.
    """
    storages, containers = set(), set()

    def count(value):
        if torch.is_tensor(value):
            storage = value.untyped_storage()
            size = storage.nbytes()
            if not size:
                return 0
            key = (("meta", id(value)) if value.device.type == "meta" else
                   (str(value.device), storage.data_ptr(), size))
            if key in storages:
                return 0
            storages.add(key)
            return size
        if isinstance(value, (dict, list, tuple)):
            if id(value) in containers:
                return 0
            containers.add(id(value))
            return sum(count(item) for item in
                       (value.values() if isinstance(value, dict) else value))
        return 0

    return count(payload)


def checkpoint_space_requirement(payload, *, extra_required_bytes=0):
    tensor_bytes = tensor_storage_bytes(payload)
    projected = tensor_bytes + int(extra_required_bytes)
    if extra_required_bytes < 0:
        raise ValueError("extra_required_bytes cannot be negative")
    safety_bytes = max(256 * 2**20, math.ceil(projected * 0.05))
    return {"tensor_bytes": tensor_bytes, "extra_required_bytes": int(extra_required_bytes),
            "safety_bytes": safety_bytes, "required_free_bytes": projected + safety_bytes}


def atomic_torch_save(payload, path, *, extra_required_bytes=0):
    """Preserve the old destination on capacity/serialization failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    requirement = checkpoint_space_requirement(payload, extra_required_bytes=extra_required_bytes)
    free = shutil.disk_usage(path.parent).free
    if free < requirement["required_free_bytes"]:
        raise RuntimeError(
            f"Insufficient checkpoint disk space: need {requirement['required_free_bytes']} "
            f"bytes free (tensor payload {requirement['tensor_bytes']}, "
            f"pending writes {requirement['extra_required_bytes']}, "
            f"safety {requirement['safety_bytes']}), have {free}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {**requirement, "serialized_bytes": path.stat().st_size}


def _resume_versions(directory):
    pattern = re.compile(r"resume_step_(\d{9,})\.pt\Z")
    return sorted((int(match.group(1)), path) for path in Path(directory).glob("resume_step_*.pt")
                  if (match := pattern.fullmatch(path.name)) is not None)


def save_resume_checkpoint(payload, path, *, keep_last=1, extra_required_bytes=0):
    """Keep `keep_last` distinct complete states; last.pt aliases the newest.

    Old versions are removed only after the new last.pt has been atomically
    installed. Epoch snapshots have another name and are never pruned here.
    Default keep_last=1 retains the historical last.pt-only behavior.
    """
    path = Path(path)
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError("keep_last must be a positive integer")
    step = int(payload["global_step"])
    versions = _resume_versions(path.parent)
    if any(previous_step >= step for previous_step, _ in versions):
        raise RuntimeError("Versioned checkpoint already exists at this or a later step; use a new output directory")
    details = atomic_torch_save(payload, path, extra_required_bytes=extra_required_bytes)
    if keep_last > 1:
        version = path.parent / f"resume_step_{step:09d}.pt"
        os.link(path, version)
        versions.append((step, version))
        discard = versions[:-keep_last]
    else:
        discard = versions
    for _, previous in discard:
        previous.unlink()
    return details


def epoch_weights_payload(full_payload):
    """Inference-compatible snapshot, explicitly lacking optimizer/RNG state."""
    keys = ("format", "trainer", "config", "suffix_training", "model", "dataset_identity",
            "plan_identity", "world_size", "global_step", "epoch", "transitions_seen",
            "initial_model_sha256", "smoke", "continuation", "snapshot_interval_epochs")
    value = {key: full_payload[key] for key in keys if key in full_payload}
    value.update(checkpoint_kind="epoch_weights_only", resume_capable=False)
    return value


def quarter_snapshot_targets(previous_seen, seen, equivalent_epoch_transitions):
    """Fractional epoch boundaries crossed by this completed optimizer update.

    Integer epochs keep their existing checkpoint_epoch_001.pt naming/path.
    Integer arithmetic avoids rounding around fractional transition thresholds.
    """
    if equivalent_epoch_transitions <= 0 or not 0 <= previous_seen <= seen:
        raise ValueError("Invalid quarter snapshot transition counters")
    first = 4 * previous_seen // equivalent_epoch_transitions + 1
    last = 4 * seen // equivalent_epoch_transitions
    return [quarter for quarter in range(first, last + 1) if quarter % 4]


def inference_snapshot_targets(previous_seen, seen, equivalent_epoch_transitions, interval_epochs):
    """Select inference snapshots; integer epochs use their existing save path."""
    if interval_epochs not in (0.25, 0.5, 1.0):
        raise ValueError("Snapshot interval must be 0.25, 0.5 or 1.0 epoch")
    stride = int(interval_epochs * 4)
    return [q for q in quarter_snapshot_targets(previous_seen, seen, equivalent_epoch_transitions)
            if q % stride == 0]


def quarter_snapshot_path(directory, quarter):
    if type(quarter) is not int or quarter < 1 or quarter % 4 == 0:
        raise ValueError("Quarter snapshot index must be a positive non-integer epoch")
    return Path(directory) / f"checkpoint_epoch_{quarter // 4:03d}.{quarter % 4 * 25:02d}.pt"


def full_resume_snapshot_path(directory, quarter):
    if type(quarter) is not int or quarter < 1:
        raise ValueError('Invalid full-resume quarter')
    return Path(directory) / f'resume_epoch_{quarter // 4:03d}.{quarter % 4 * 25:02d}.pt'


def retain_full_resume_snapshots(full_path, payload):
    """Keep quarter-boundary optimizer/RNG states as hard links, without copying."""
    full_path = Path(full_path)
    if payload.get('resume_capable') is not True:
        raise ValueError('A full optimizer/RNG checkpoint is required')
    paths = []
    for quarter in payload.get('full_resume_snapshot_targets', []):
        target = full_resume_snapshot_path(full_path.parent, quarter)
        if target.exists():
            if not os.path.samefile(full_path, target):
                raise FileExistsError(target)
        else:
            os.link(full_path, target)
        paths.append(str(target))
    return paths


def quarter_weights_payload(full_payload, quarter):
    quarter_snapshot_path(".", quarter)  # Validate before constructing metadata.
    epoch_transitions = full_payload["suffix_training"]["equivalent_epoch_transitions"]
    if full_payload["transitions_seen"] * 4 < quarter * epoch_transitions:
        raise ValueError("Checkpoint precedes the requested quarter boundary")
    value = epoch_weights_payload(full_payload)
    value.update(snapshot_equivalent_epoch=quarter / 4,
                 equivalent_epoch=full_payload["transitions_seen"] / epoch_transitions)
    return value


def repair_quarter_weights_snapshots(full_payload, output_directory):
    """Finish only fractional snapshots attached to this exact full checkpoint.

    Ordinary rolling checkpoints have an empty target list: a later model must
    never be used to fabricate a missing snapshot from an earlier boundary.
    """
    targets = full_payload.get("quarter_snapshot_targets", [])
    if not targets:
        return []
    if not full_payload.get("quarter_epoch_snapshots", False):
        raise ValueError("Quarter targets require the quarter snapshot policy")
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate quarter snapshot targets")
    results = []
    for quarter in targets:
        path = quarter_snapshot_path(output_directory, quarter)
        expected = quarter_weights_payload(full_payload, quarter)
        if not path.exists():
            atomic_torch_save(expected, path)
            action = "repaired"
        else:
            actual = torch.load(path, map_location="meta", weights_only=False)
            keys = ("format", "config", "dataset_identity", "plan_identity", "global_step", "epoch",
                    "transitions_seen", "initial_model_sha256", "checkpoint_kind", "resume_capable",
                    "snapshot_equivalent_epoch", "equivalent_epoch")
            if any(actual.get(key) != expected.get(key) for key in keys):
                raise ValueError(f"Existing quarter snapshot metadata differs: {path}")
            models = actual.get("model", {})
            if models.keys() != expected["model"].keys() or any(
                    models[name].shape != value.shape or models[name].dtype != value.dtype
                    for name, value in expected["model"].items()):
                raise ValueError(f"Existing quarter snapshot model structure differs: {path}")
            action = "verified"
        results.append({"action": action, "snapshot_equivalent_epoch": quarter / 4,
                        "global_step": full_payload["global_step"], "path": str(path)})
    return results


def repair_epoch_weights_snapshot(full_payload, output_directory):
    """Idempotently finish an epoch snapshot interrupted after committing last.pt.

    Only an exact epoch-boundary full checkpoint can repair a snapshot. Existing
    files are verified, never silently replaced. Loading to meta checks metadata
    and model shapes without allocating another full CPU copy of the weights.
    """
    history = full_payload.get("history", [])
    epoch = full_payload.get("epoch", 0)
    if (not full_payload["config"]["train"].get("epoch_weights_only", False)
            or epoch < 1 or len(history) != epoch
            or history[-1].get("global_step") != full_payload["global_step"]):
        return None
    path = Path(output_directory) / f"checkpoint_epoch_{epoch:03d}.pt"
    expected = epoch_weights_payload(full_payload)
    if not path.exists():
        atomic_torch_save(expected, path)
        action = "repaired"
    else:
        actual = torch.load(path, map_location="meta", weights_only=False)
        keys = ("format", "config", "dataset_identity", "plan_identity", "global_step", "epoch",
                "transitions_seen", "initial_model_sha256", "checkpoint_kind", "resume_capable")
        if any(actual.get(key) != expected.get(key) for key in keys):
            raise ValueError(f"Existing epoch snapshot metadata differs from resume checkpoint: {path}")
        models = actual.get("model", {})
        if models.keys() != expected["model"].keys() or any(
                models[name].shape != value.shape or models[name].dtype != value.dtype
                for name, value in expected["model"].items()):
            raise ValueError(f"Existing epoch snapshot model structure differs: {path}")
        action = "verified"
    return {"action": action, "epoch": epoch, "path": str(path)}
