"""Capacity-constrained deterministic heuristic, plus reproducible candidates."""
import hashlib
import numpy as np


def capacities(d, cap=50):
    if d < 2 or cap < 2:
        raise ValueError('dimension and capacity must be >=2')
    k = (d + cap - 1) // cap
    return np.array([d // k + (i < d % k) for i in range(k)])


def validate(labels, cap=50):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('integer assignments[D] required')
    counts = np.bincount(labels, minlength=len(capacities(len(labels), cap)))
    if not np.array_equal(counts, capacities(len(labels), cap)):
        raise ValueError('invalid balanced partition capacity/coverage')
    return True


def key(labels):
    # Canonicalize group IDs: changing group names is not a new partition.
    groups = sorted(tuple(np.flatnonzero(labels == g)) for g in np.unique(labels))
    return hashlib.sha256(repr(groups).encode()).hexdigest()


def random_partition(d, rng, cap=50):
    labels = np.empty(d, np.int64)
    order = rng.permutation(d)
    start = 0
    for g, count in enumerate(capacities(d, cap)):
        labels[order[start:start+count]] = g
        start += count
    return labels



