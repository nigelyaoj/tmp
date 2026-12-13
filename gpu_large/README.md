# Large-dimensional GPU BBOB evaluation

This isolated implementation runs the existing BF16 512M E1 policy on all 24
BBOB functions at D=10000. Original benchmark and policy source files are kept.

## Experiment contract

- BBOB instance 1, 20 independent repeats batched together.
- Full budget: 100*D evaluations per repeat, including initial, parent and child
  evaluations. At D10000 this is 1,000,000 FE per repeat and 480,000,000 FE for
  the full suite.
- OFM retains its N100/D100 interface, BF16 autocast, original MoE routing and
  CPU token-count synchronization. Groups use the original balanced partition.
- New-dimensional seeds use the existing catalog's deterministic SHA256 rule.
- Population initialization and per-visit Gaussian proposal noise retain the
  original NumPy streams. Noise is staged in bounded host chunks, then the whole
  plan resides on CUDA throughout search.
- Population, scores, context, proposals, selection and objective evaluation
  remain on CUDA. Initialization and result serialization still use the CPU.

## Function initialization

Full dense FP64 rotations are constructed from the original BBOB 2009 shuffled
Park-Miller / Box-Muller stream. `random_stream.cpp` generates this stream with
bounded extra host memory. `rotation_mgs.py` performs right-looking modified
Gram-Schmidt on CUDA, preserving the native order of projections, scalar dot
products, normalization and subtraction for each individual column. FMA fusion
is disabled in these kernels. Large rotation files are not written to disk.

Householder QR was investigated but was excluded from the final implementation:
its rounding differences failed strict native checks for sensitive functions.

The evaluator preserves the original F19 optimum-metadata initialization order.
Some functions use cuBLAS FP64 matrix composition, so this backend does not
claim complete bitwise identity with the archived native implementation.

## Checks and artifacts

`python -m gpu_large.validate --assets ASSETS --out VALIDATION` checks all 24
functions at D500 and D1000 against the archived native implementation. The
acceptance tolerance remains `1e-10 + 1e-10*abs(reference-fopt)`. It includes
uniform, boundary, near-optimum and duplicate points, and checks optimum
metadata and the Gaussian random stream.

Before each D10000 search, full and incremental scoring are compared on 2,000
points across all 20 repeats. Final incumbents are re-scored using full dense
transforms. Diagnostic evaluations are outside the search FE ledger.

Each problem writes `config.json`, `history.json`, `per_run.json`, `per_run.csv`,
`winners.npy` and `summary.json`. Failures write `error.json`. Suite artifacts
include immutable source snapshots, validation results, per-GPU process IDs,
telemetry, timing, and combined per-function / per-repeat summaries.

`run_bbob_large_suite.py` launches one persistent model per GPU, with three
functions per worker for an eight-GPU run. Current runs record other GPU
processes present at launch; shared-machine timings are not isolated hardware
benchmarks. `TMPDIR` must point to a writable filesystem with free space for
the small compiler temporaries.

The present in-memory runner intentionally limits dimensions to 10000.
50000D needs additional matrix-lifetime and noise-memory work before launch.
