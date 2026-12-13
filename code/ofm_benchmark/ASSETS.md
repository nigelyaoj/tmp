# OFM benchmark installation

Run the following command at the repository root on a Linux x86_64 login node. Put the checkout on storage shared by the evaluation nodes.

```bash
bash scripts/setup_ofm_eval.sh
```

The script installs the dependencies, downloads the [benchmark data from the project's GitHub Release](https://github.com/LiYichen99/scaling_law_AM/releases/tag/ofm-benchmark-assets-v1), verifies the archive, and builds the high-dimensional BBOB CPU backend. The evaluation launcher automatically uses the resulting `.ofm-eval/` directory. The training team supplies its pretraining and RL checkpoint paths separately when starting evaluation.

### Cluster requirements

- Linux x86_64 with glibc 2.28 or later, Bash, curl, Python 3, flock, sha256sum and a C++17 compiler. The optional high-dimensional CUDA scoring backend also uses nvcc.
- The login node needs access to GitHub, PyPI and the official PyTorch wheels. If Python 3.11 is unavailable, uv downloads a managed interpreter. Compute nodes can reuse the shared installation.
- Private GitHub Release downloads use an existing GitHub CLI login, HTTPS git credentials or a read-only repository token provided through `GH_TOKEN`.
- To use a different shared installation directory, pass it as the single argument to the setup command. Then pass `--python DIR/venv/bin/python --assets-root DIR/assets` to the evaluation launcher.

### Installed files

| Directory | Contents |
|---|---|
| `.ofm-eval/venv/` | PyTorch policy inference, IOH, XGBoost and numerical objectives |
| `.ofm-eval/control/` | JAX, Brax and MuJoCo for continuous-control simulation. The launcher selects this interpreter automatically. |
| `.ofm-eval/assets/` | Objective code, CEC shift/rotation tables, 177 HPO-B surrogates, 80 Protein Docking targets, UAV terrain, high-dimensional benchmark source and control task adapters |

The private release contains 391,287,691 bytes. Its SHA-256 is `cfb6a247b1add59ad005b7a97b66071cee4b16e378d2af68b5a01e211c9857cc`. Separate Python environments let PyTorch 2.6.0+cu124 load its pinned cuDNN 9.1.0.70 and the JAX CUDA plugin load cuDNN 9.8. Both are prepared by the same command.
