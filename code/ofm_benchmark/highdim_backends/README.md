## High-dimensional OFM benchmark

The optimisation loop mirrors `experiments/highdim_gpu/vendor/random_am_portable/trajectory_bbob.py` in the reference evaluation archive. Each random partition covers every coordinate exactly once. At D905, five groups contain 90 coordinates and five contain 91. The order of visits within each cycle is canonical, and a new permutation is drawn on the next cycle using a case-local random stream. Each visit uses a single new H1 forward pass with the selected checkpoint's precision and no history from other visits.

The global incumbent always represents a full point with a real evaluation. For each group, freeze its complement to the current incumbent, insert each stored parent into this context, and evaluate all 100 full points. The policy proposes 100 children in group coordinates, and those children are evaluated in the same frozen context. The best 100 of the 200 survive, using the original stable ordering for ties. The incumbent changes only when a full evaluation improves it. The array of stored group survivors is not itself an evaluated full population. Initialization and contextual parent reevaluations both consume budget. If only 100 FE remain at the start of a visit, the final parent evaluations are counted and the optimizer stops.

### Scoring backends

CEC2013-LSGO uses separate archived NumPy reference instances for parallel repeats. Its F14 has no published optimum in this protocol. BBOB can reuse one native problem per batch of repeats. Additional environment settings:

| Variable | Default | Use |
|---|---|---|
| `OFM_HIGH_BBOB` | `auto` | Try the archived FP64 CUDA implementation on the current device and check its scores. `cpu` selects the reference native implementation. `cuda` makes unavailable or failing acceleration an error. The archive's seven CPU-only functions still use the exact CPU route. |
| `OFM_NATIVE_CACHE` | `~/.cache/ofm_native` | Writable location for building the native library and reusing rotation matrices. Large dimensions can use multiple GiB. |
| `SOEA_ROTATION_CACHE` | `$OFM_NATIVE_CACHE/rotations` | Optional separate rotation cache on local scratch. |

The slim asset bundle contains benchmark sources. Load the cluster's CUDA compiler and C++ compiler for the optional CUDA scoring route. The build supplies the compute architecture of the worker's GPU. The full reference archive can also use its existing locally built libraries. Before accelerated scoring for a group of repeats, the worker regenerates 100 qualification coordinates, substitutes the four archived reference points, and checks both coordinates and scores against `qualifications.json`. This file contains SHA-256 digests from the 233 archive's verified CPU receipts for all 96 function/dimension combinations, instance 1. Qualification calls use a separate ledger. The final rows record the objective backend, initial FE, parent FE, child FE and policy calls for each repeat.

### Replaying the cross-check

With the full reference archive available, from the repository root:

```bash
PYTHONPATH=.:pretrain/src python -m unittest ofm_benchmark.highdim_backends.test_highdim
PYTHONPATH=.:pretrain/src python -m ofm_benchmark.highdim_backends.audit /path/to/metabbo_experiments_20261126
```

The second command feeds a deterministic, tie-producing proposal to both the archive's original CCGA engine and this implementation. It compares the exact ordered bytes of every full evaluated point and its score, final objective, FE, cycle count and model-call count. It covers real BBOB F1 D500 (2,400 FE) and CEC2013 F14 D905 (4,600 FE), including repartitioning and a parent-only final visit. The unit tests separately exercise the native checkpoint model interface, group-local padded Gaussian noise, and isolation between repeats. These checks exercise the algorithm and objective interface, independently of access to the two trained weights.
