"""Materialize only the inference dependencies and the six requested checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

WEIGHTS = {
    "pom_md_baseline": "metadistill/checkpoints/baselines/pom_original.pt",
    "metadistill_pom": "metadistill/checkpoints/metadistill/bbob/pom.pt",
    "lde_md_baseline": "metadistill/checkpoints/baselines/lde_policy_gradient.pt",
    "evotf": "evosax/algorithms/ckpt/evotf/2024_03_SNES_small.pkl",
    "rlepso": "metaevobox/model/bbob-10D/difficult/RLEPSO.pkl",
    "gleet": "metaevobox/model/bbob-10D/difficult/GLEET.pkl",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    vendor = root / "vendor"
    models = root / "models"
    models.mkdir(exist_ok=True)
    records = {}
    for method, rel in WEIGHTS.items():
        src = args.legacy / rel
        dst = models / src.name
        shutil.copyfile(src, dst)
        fingerprint = hashlib.sha256(src.read_bytes()).hexdigest()
        if fingerprint != hashlib.sha256(dst.read_bytes()).hexdigest():
            raise ValueError(f"Bad checkpoint copy: {dst}")
        records[method] = dict(file=dst.name, original=rel, bytes=dst.stat().st_size, sha256=fingerprint)
    (models / "manifest.json").write_text(json.dumps(records, indent=2)+"\n")
    files = """metabbo_benchmark/__init__.py metabbo_benchmark/algorithms.py metabbo_benchmark/config.py
    metabbo_benchmark/evotf_runner.py metabbo_benchmark/metadistill_runner.py
    metadistill/__init__.py metadistill/settings.py metadistill/optimizers/pom.py metadistill/optimizers/lde.py
    metadistill/optimizers/utils.py metadistill/optimizers/base_model.py
    metadistill/configs/pom_config.json metadistill/configs/pom_d10_pop100_eval.json
    metadistill/configs/lde_pg_pop200_d10_sample_h64.json
    metaevobox/LICENSE metaevobox/rl/ppo.py metaevobox/rl/basic_agent.py metaevobox/rl/utils.py
    metaevobox/environment/optimizer/learnable_optimizer.py metaevobox/environment/problem/basic_problem.py
    metaevobox/environment/optimizer/rlepso_optimizer.py metaevobox/environment/optimizer/gleet_optimizer.py
    metaevobox/baseline/metabbo/rlepso.py metaevobox/baseline/metabbo/gleet.py metaevobox/baseline/metabbo/networks.py
    evosax/LICENSE evosax/types.py evosax/core/fitness_shaping.py evosax/algorithms/base.py
    evosax/algorithms/distribution_based/base.py evosax/algorithms/distribution_based/evotf_es.py
    evosax/algorithms/distribution_based/xnes.py evosax/algorithms/distribution_based/discovered_es.py
    evosax/learned_evolution/les_tools.py evosax/learned_evolution/fitness_shaping.py
    evosax/learned_evolution/evotf_tools/**/*.py""".split()
    for pattern in files:
        sources = sorted(args.legacy.glob(pattern))
        if not sources:
            raise FileNotFoundError(pattern)
        for path in sources:
            dst = vendor / path.relative_to(args.legacy)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, dst)
    for p in ("hdcore.py", "remaining/adapters.py", "remaining/__init__.py"):
        (vendor/p).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(args.frozen/p, vendor/p)
    (vendor/"configs").mkdir(exist_ok=True)
    shutil.copyfile(args.legacy.parent/"configs/continuous_v2.toml", vendor/"configs/continuous_v2.toml")
    for path in sorted(vendor.rglob("*")):
        if path.is_dir() and path.name not in {"configs","__pycache__"}:
            (path/"__init__.py").touch(exist_ok=True)
    (vendor/"evosax/algorithms/distribution_based/__init__.py").write_text("from .evotf_es import EvoTF_ES\n")
    (vendor/"metaevobox/environment/optimizer/__init__.py").write_text(
        "from .gleet_optimizer import GLEET_Optimizer\nfrom .rlepso_optimizer import RLEPSO_Optimizer\n")
    p = vendor/"metaevobox/rl/ppo.py"
    p.write_text(p.read_text().replace("from ..environment.parallelenv.parallelenv import ParallelEnv",
                                       "# Inference-only package: no parallel training environments."))
    p = vendor/"metabbo_benchmark/algorithms.py"
    insert = "    if spec.name in config.checkpoints:"
    original = p.read_text().replace("    + A2M_CONTINUE_CHECKPOINT_VARIANTS\n):",
                                    "    # Omit unrelated A2M checkpoint variants in this bundle.\n):")
    assert original.count(insert) == 1
    filenames = {k:v["file"] for k,v in records.items()}
    p.write_text(original.replace(insert, f"    bundled = {filenames!r}\n"
                             '    if spec.name in bundled:\n'
                             '        return Path(__file__).resolve().parents[2] / "models" / bundled[spec.name]\n'+insert))
    runner = (args.legacy/"metabbo_benchmark/runner.py").read_text()
    (vendor/"metabbo_benchmark/runner.py").write_text(
        '"""Frozen inference-only CappedEnvironment from the original runner."""\n'
        'from typing import Any\nfrom .problems import BudgetExhausted\n\n'+
        runner[runner.index("class CappedEnvironment:"):runner.index("        return None\n", runner.index("    def get_env_attr"))+len("        return None\n")])
    source = (args.legacy/"metabbo_benchmark/problems.py").read_text()
    import ast
    cls = next(node for node in ast.parse(source).body if getattr(node,"name","")=="BudgetExhausted")
    (vendor/"metabbo_benchmark/problems.py").write_text(ast.get_source_segment(source,cls)+"\n")
    print(json.dumps({key:v["bytes"] for key,v in records.items()}))


if __name__ == "__main__":
    main()
