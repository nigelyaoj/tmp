"""Small dependency-free persistence helpers. No server-specific paths."""
import hashlib
import json
import os
from pathlib import Path
import random
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    # Canonicalize integer object keys before sorting; otherwise a freshly built
    # {10:...,100:...,20:...} and its JSON-loaded form have different identities.
    value = json.loads(json.dumps(value, allow_nan=False))
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_json(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()


def rng_state(device):
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(value, device):
    import numpy as np
    import torch
    random.setstate(value['python']); np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(value['cuda'], device)


def source_fingerprint():
    """Root-independent identity of the executed Python packages."""
    root=Path(__file__).resolve().parents[1]
    files={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*.py'))}
    return json_hash(files)


def compatible_run_identity(saved, current):
    """Compare resume identities, including the original one-microbatch format."""
    if saved.get('grad_accum_steps', 1) != current.get('grad_accum_steps', 1):
        return False
    if any(saved.get(key) != value for key, value in current.items()
           if key not in ('code', 'grad_accum_steps')):
        return False
    if saved.get('code') == current['code']:
        return True
    if current.get('grad_accum_steps', 1) != 1:
        return False
    # Keep both ends pinned: a future or locally modified trainer does not
    # silently inherit this exception. The checkpoint retains its original ID.
    path = Path(__file__).resolve().parents[2] / 'inputs' / 'resume_code_compatibility.json'
    allowed = json.loads(path.read_text())
    return saved.get('code') in allowed.get(current['code'], [])


class Events:
    """A single append-only stream for deterministic cloud replay/export."""
    def __init__(self, out):
        self.out = Path(out)
        self.path = self.out / 'events.jsonl'
        self.sequence = 0
        self.attempt = 0
        if self.path.exists():
            # On resume a partially written final line is ignored/truncated;
            # already completed events retain their original IDs.
            end = 0
            with self.path.open('rb') as f:
                for line in f:
                    if not line.endswith(b'\n'): break
                    row = json.loads(line); self.sequence = row['event_id']; end += len(line)
                    self.attempt = max(self.attempt, row.get('attempt',0)+1)
            with self.path.open('r+b') as f: f.truncate(end)

    def emit(self, kind, step, progress_epoch, **values):
        self.sequence += 1
        row = dict(event_id=self.sequence, kind=kind, global_step=int(step),
                   source_epoch=float(progress_epoch), attempt=self.attempt, wall_time=time.time(), **values)
        append_json(self.path, row)
        return row
