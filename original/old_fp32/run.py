"""Linux entry point for frozen AM + random balanced grouping on BBOB."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from selection import atomic_json
from trajectory_bbob import run

ROOT = Path(__file__).resolve().parent
ORIGINAL = 'ce59e245df9327b0ab3dae45622ae78ff1ce635bab3d3f85d4a6b0e57c7e7463'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def resolve_checkpoint(path, root):
    if path:
        return Path(path).expanduser().resolve(strict=True)
    if not root:
        raise ValueError('Set AM_ROOT or supply --checkpoint.')
    directory = Path(root).expanduser().resolve(strict=True)
    matches = sorted(set(p.resolve() for p in directory.rglob('batch_0010/model.pt') if p.is_file()))
    if len(matches) != 1:
        raise ValueError(f'Found {len(matches)} batch_0010/model.pt files under {directory}; specify --checkpoint.')
    return matches[0]

def proposer(am):
    def propose(x, y, indices, lb, ub, seed):
        parent = np.clip(2*(x-lb)/(ub-lb)-1, -1, 1).astype(np.float32)
        width = len(indices)
        padded = np.zeros((len(parent), 100), dtype=np.float32)
        padded[:, :width] = parent
        child = am.predict([(padded, y.astype(np.float64), seed, width)])[0][:, :width]
        return np.clip(lb+(child.astype(np.float64)+1)*(ub-lb)/2, lb, ub)
    return propose

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=os.getenv('AM_CHECKPOINT'))
    parser.add_argument('--root', default=os.getenv('AM_ROOT'))
    parser.add_argument('--config', type=Path, help='Local ModelConfig JSON for a different compatible checkpoint')
    parser.add_argument('--dims', type=int, nargs='+', default=[500,1000,3000,5000])
    parser.add_argument('--functions', type=int, nargs='+', default=list(range(1,25)))
    parser.add_argument('--suite', choices=['all','bbob','cec2013'], default='all')
    parser.add_argument('--cec-functions', type=int, nargs='+', default=list(range(1,16)))
    parser.add_argument('--repeats', type=int, default=20, help='Runs per function and dimension (default: 20)')
    parser.add_argument('--out', type=Path, default=ROOT.parents[1]/'results_ofm')
    args = parser.parse_args()
    if set(args.dims) - {500, 1000, 3000, 5000} or not 1 <= args.repeats <= 20:
        parser.error('Use a released dimension and 1-20 repeats. D10000 is paused.')
    sys.path.insert(0, str(ROOT.parents[1]))
    from common import frozen_protocol, CHECKPOINT, CHECKSUM
    seeds = frozen_protocol().seed_map()
    args.checkpoint = args.checkpoint or str(CHECKPOINT)
    if args.config is not None:
        parser.error('The OFM baseline uses its frozen model configuration.')
    if any(not 1<=f<=15 for f in args.cec_functions):
        parser.error('CEC function IDs are 1–15.')
    if any(d < 100 or d % 100 for d in args.dims) or any(not 1<=f<=24 for f in args.functions) or args.repeats<1:
        parser.error('Dimensions must be positive multiples of 100, functions 1–24, repeats >= 1.')
    checkpoint = resolve_checkpoint(args.checkpoint, args.root)
    sha = digest(checkpoint)
    if sha != ORIGINAL and args.config is None:
        parser.error('Different checkpoint: supply its matching --config. Only the 100-D 512M architecture is supported.')
    cfg = args.config or ROOT/'am_model_config.json'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    sys.path.insert(0, str(ROOT/'benchmark'))
    from bbob import BBOBProblem, backend_metadata
    backend = backend_metadata() if args.suite != 'cec2013' else {}
    from cec_problem import CECProblem
    from am import AM
    import torch
    import fcntl
    am = AM(checkpoint, cfg)
    propose = proposer(am)
    code = hashlib.sha256()
    for file in sorted([*ROOT.glob('*.py'), *(ROOT/'native').rglob('*.py'), *(ROOT/'cec_reference').rglob('*.py'), *(ROOT/'cec_reference').rglob('*.txt')]):
        code.update(file.relative_to(ROOT).as_posix().encode()+b'\0'+file.read_bytes())
    spec = dict(checkpoint_sha256=sha, config_sha256=digest(cfg), code_sha256=code.hexdigest(),
                torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), instance=1, capacity=100, population=100)
    print(json.dumps(dict(checkpoint=str(checkpoint), **spec)), flush=True)
    tasks = []
    if args.suite in ('all','bbob'):
        tasks.extend(('bbob',d,args.functions) for d in args.dims)
    if args.suite in ('all','cec2013'):
        tasks.extend(('cec2013',905 if f in (13,14) else 1000,[f]) for f in args.cec_functions)
    for suite,d,functions in tasks:
        for f in functions:
            for r in range(args.repeats):
                seed = seeds[('cec2013-lsgo' if suite=='cec2013' else 'bbob', f, d, r)]
                case = dict(**spec, method='OFM_random_grouping', suite=suite, dimension=d, fid=f, repeat=r, seed=seed, budget=100*d)
                if suite=='bbob':
                    case['bbob_binary']=backend['binary_sha256']
                signature = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
                folder = args.out/suite/f'd{d}_f{f:02}_r{r:02}'
                folder.mkdir(parents=True, exist_ok=True)
                with (folder/'case.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    result = folder/'result.json'
                    if result.exists():
                        saved = json.loads(result.read_text())
                        if saved['signature'] != signature or saved['evaluations'] != 100*d:
                            raise ValueError(f'Existing result conflicts: {folder}')
                        continue
                    prev = folder/'latest.json'
                    old = folder/json.loads(prev.read_text())['chunk'] if prev.exists() else None
                    def retain_latest(chunk):
                        nonlocal old
                        if old and old != chunk:
                            old.unlink(missing_ok=True)
                        old = chunk
                    problem_class = BBOBProblem if suite=='bbob' else CECProblem
                    with problem_class(f,1,d) as problem:
                        stats = run(problem, propose, folder, seed=seed, dimension=d, budget=100*d,
                                    capacity=100, population_size=100, signature=signature, cycle_observer=retain_latest)
                        if stats['evaluations'] != 100*d:
                            raise RuntimeError('Incorrect terminal evaluation count')
                        atomic_json(result, dict(**case, **stats, signature=signature, fopt=problem.optimum,
                                                error=None if problem.optimum is None else max(0.,stats['best']-problem.optimum)))
                    print(f'{folder}: {stats["evaluations"]} FE, best={stats["best"]}', flush=True)

if __name__ == '__main__':
    main()
