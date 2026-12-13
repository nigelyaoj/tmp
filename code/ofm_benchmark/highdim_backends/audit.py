"""Replay the original archive and compare *every* objective request and score.

Run from the repository root with an unpacked full reference archive, including
its diagnostic/reference Python scripts, rather than the slim production assets.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

from ofm_benchmark.highdim import Proposal, run_cases
from ofm_benchmark.highdim_backends import objective


class Recorder:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.hash = hashlib.sha256()
        self.counts = []

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def eval_many(self, x):
        # Archive may reuse buffers. Hash synchronously while the request is live.
        self.hash.update(np.ascontiguousarray(x).tobytes())
        y = self.wrapped.eval_many(x)
        self.hash.update(np.ascontiguousarray(y).tobytes())
        self.counts.append(len(y))
        return y


def simple_proposal(r):
    # Alternate ties and innovations to exercise stable environmental selection.
    y = r.parent.copy()
    eps = np.random.default_rng(r.seed).uniform(-.5, .5, y[::2].shape)
    y[::2] = np.clip(y[::2] * .7 + eps, r.lower, r.upper)
    return y


def audit(archive):
    from types import SimpleNamespace
    vendor = archive / "experiments/highdim_gpu/vendor/random_am_portable"
    sys.path.insert(0, str(vendor))
    try:
        from trajectory_bbob import run
        for suite, fid, dim, budget in (("bbob", 1, 500, 2400), ("cec2013-lsgo", 14, 905, 4600)):
            cpu = SimpleNamespace(type="cpu")
            case = dict(seed=20261128, dimension=dim, budget=budget)
            with tempfile.TemporaryDirectory() as tmp, objective(archive, suite, fid, 1, dim, cpu) as (raw, _):
                a = Recorder(raw)
                def original(x, y, indices, lo, hi, seed):
                    return simple_proposal(Proposal(x, y, lo, hi, seed))
                reference = run(a, original, tmp, seed=case["seed"], dimension=dim, budget=budget,
                                capacity=100, population_size=100)
            with objective(archive, suite, fid, 1, dim, cpu) as (raw, _):
                b = Recorder(raw)
                row = run_cases([case], [b], lambda r: [simple_proposal(x) for x in r])[0]
            assert (a.counts == b.counts and sum(a.counts) == row["FE"] == reference["evaluations"] == budget)
            assert a.hash.digest() == b.hash.digest() and row["best_raw"] == reference["best"]
            assert row["model_calls"] == reference["am_calls"] and row["cycles"] == reference["cycles"]
            print(suite, fid, dim, row["FE"], row["cycles"], row["best_raw"], a.hash.hexdigest(), flush=True)
    finally:
        sys.path.remove(str(vendor))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    audit(parser.parse_args().archive.resolve())
