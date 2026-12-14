"""Single-case accounting shared by all baseline adapters."""
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np


class BudgetReached(RuntimeError):
    pass


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    with tmp.open('x') as stream:
        json.dump(data, stream, allow_nan=False, separators=(',', ':'))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class IOHReference:
    def __init__(self, fid, dim):
        import ioh
        self.raw = ioh.get_problem(fid, instance=1, dimension=dim, problem_class=ioh.ProblemClass.BBOB)
        self.dimension = dim
        self.lower_bounds = self.raw.bounds.lb
        self.upper_bounds = self.raw.bounds.ub
        self.optimum = float(self.raw.optimum.y)
        self.optimum_kind = 'global_minimum'

    @property
    def evaluations(self):
        return self.raw.state.evaluations

    def eval_many(self, x):
        return np.asarray(self.raw(x), dtype=np.float64).reshape(-1)

    def close(self):
        pass


def reference(suite, fid, dim):
    if suite == 'bbob':
        return IOHReference(fid, dim)
    from cpu_ref.lsgo import LSGOProblem
    return LSGOProblem('cec2013-lsgo', fid, dim, 1)


class Tracked:
    # Optimizers only receive black-box values. Ground truth is used in reporting.
    optimum = None

    def __init__(self, raw, suite, fid, dimension, budget, folder, audit=False):
        self.raw = raw
        self.suite = suite
        self.function = self.fid = fid
        self.dim = self.dimension = dimension
        self.instance = 1
        self.name = f'{suite}-F{fid}-D{dimension}'
        self.lower_bounds = np.array(raw.lower_bounds, dtype=np.float64)
        self.upper_bounds = np.array(raw.upper_bounds, dtype=np.float64)
        assert self.lower_bounds.shape == self.upper_bounds.shape == (dimension,)
        assert np.all(self.lower_bounds == self.lower_bounds[0]) and np.all(self.upper_bounds == self.upper_bounds[0])
        self.lb, self.ub = float(self.lower_bounds[0]), float(self.upper_bounds[0])
        self.budget = budget
        self.evaluations = 0
        self.best = float('inf')
        self.best_x = None
        self.best_x_sha256 = None
        self.best_fe = 0
        self.folder = Path(folder)
        self.ledger = np.memmap(self.folder/'ledger.i64', mode='w+', dtype='<i8', shape=(3,))
        self.started = time.monotonic()
        self.next_report = self.started + 20
        self.interval = max(1, budget//200)
        self.curve = []
        self.requests = {}
        self.first = hashlib.sha256()
        self.first_count = 0
        self.audit = audit
        self.keep_validation_x = audit and os.getenv('HD_VALIDATION_HASH_ONLY') != '1'
        self.trace = hashlib.sha256() if audit else None
        self.candidates = hashlib.sha256() if audit else None
        self.time_objective = 0.

    @property
    def fes(self):
        return self.evaluations

    @property
    def remaining(self):
        return self.budget - self.evaluations

    def eval_many(self, points):
        if self.remaining <= 0:
            raise BudgetReached()
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != self.dim or not len(points):
            raise ValueError(f'Invalid candidate shape: {points.shape}')
        n = min(len(points), self.remaining)
        x = np.ascontiguousarray(points[:n])
        if not np.isfinite(x).all() or np.any(x < self.lb) or np.any(x > self.ub):
            raise ValueError('Candidate outside the declared finite search domain')
        self.ledger[0] += n
        before = getattr(self.raw, 'evaluations', None)
        t = time.monotonic()
        y = np.asarray(self.raw.eval_many(x), dtype=np.float64).reshape(-1)
        self.time_objective += time.monotonic() - t
        self.ledger[1] += len(y)
        if len(y) != n or not np.isfinite(y).all():
            raise FloatingPointError('Objective returned invalid observations')
        if before is not None and self.raw.evaluations - before != n:
            raise RuntimeError('Objective and outer FE counts disagree')
        take = min(n, 100-self.first_count)
        if take:
            self.first.update(x[:take].tobytes())
            self.first_count += take
        if self.audit:
            # Payload framing captures the actual dependency/batch boundaries.
            self.trace.update(n.to_bytes(8, 'little'))
            self.trace.update(x.tobytes())
            self.candidates.update(x.tobytes())
            self.trace.update(y.tobytes())
        self.requests[n] = self.requests.get(n, 0) + 1
        start = self.evaluations
        for fe in range(((start//self.interval)+1)*self.interval, start+n+1, self.interval):
            self.curve.append((fe, min(self.best, float(np.min(y[:fe-start])))))
        idx = int(np.argmin(y))
        if y[idx] < self.best:
            self.best = float(y[idx])
            if self.audit:
                self.best_x_sha256 = hashlib.sha256(x[idx].tobytes()).hexdigest()
            if self.keep_validation_x:
                self.best_x = x[idx].copy()
            self.best_fe = start+idx+1
        self.evaluations += n
        self.ledger[2] = self.evaluations
        now = time.monotonic()
        if now >= self.next_report:
            atomic_json(self.folder/'progress.json', dict(FE=self.evaluations, best=self.best, elapsed=now-self.started))
            self.next_report = now + 20
        if n < len(points):
            raise BudgetReached()
        return y

    def eval(self, points):
        x = np.asarray(points)
        return float(self.eval_many(x[None])[0]) if x.ndim == 1 else self.eval_many(x)

    __call__ = eval

    def finish(self):
        if list(self.ledger) != [self.budget]*3 or self.best_fe <= 0:
            raise RuntimeError(f'Incomplete FE ledger {self.ledger.tolist()} / {self.budget}')
        if not self.curve or self.curve[-1][0] != self.budget:
            self.curve.append((self.budget, self.best))
        self.ledger.flush()
        target = self.folder/'observations.npz'
        payload = dict(fe=np.array([v[0] for v in self.curve],dtype=np.int64),
                       best=np.array([v[1] for v in self.curve],dtype=np.float64))
        if self.keep_validation_x:
            # Old, already-running qualification parents still expect this
            # temporary field. The compactor removes it after the pair finishes.
            payload['best_x'] = self.best_x
        with target.open('xb') as f:
            np.savez_compressed(f,**payload)
            f.flush()
            os.fsync(f.fileno())
        return dict(FE=self.evaluations, best_raw=self.best, best_fe=self.best_fe,
                    observations_sha256=file_sha(target), first_points_sha256=self.first.hexdigest(),
                    best_x_sha256=self.best_x_sha256,
                    curve_format='legacy-validation' if self.keep_validation_x else 'fitness-fe-v1',
                    first_points_count=self.first_count, objective_seconds=self.time_objective,
                    request_size_histogram=self.requests,
                    trace_sha256=self.trace.hexdigest() if self.audit else None,
                    candidates_sha256=self.candidates.hexdigest() if self.audit else None)
