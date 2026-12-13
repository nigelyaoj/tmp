"""Run with PYTHONPATH=pretrain/src:. python -m unittest ofm_benchmark.lowcontrol_test."""
from pathlib import Path
import os
import unittest

import numpy as np
import torch

from causal_population.config import ModelConfig
from causal_population.model import CausalPopulationTransformer
from causal_population.inference import CausalOptimizer

from . import lowdim


def tiny_model():
    torch.manual_seed(123)
    cfg = ModelConfig(model_dim=10, d_model=32, n_heads=4, n_layers=2, population_size=100,
                      moe_num_experts=4, moe_top_k=2, rank_encoding='none', temporal_sdpa_fp32=True)
    return CausalPopulationTransformer(cfg).eval()


class PolicyReplay(unittest.TestCase):
    def test_native_init_and_full_history(self):
        torch.set_num_threads(1)
        model = tiny_model()
        cases = [dict(seed=s, dimension=4, budget=400) for s in (3113, 8017)]
        lo = np.array([-4., -1., 2., 12.])
        hi = lo + [10., 3., 1., .1]
        observed = []

        def objective(points):
            return (points ** 2).sum(axis=-1)

        def capture(points):
            observed.append(points.copy())
            return objective(points)

        rows, winners = lowdim.rollout(model, cases, lo, hi, capture)
        for lane, case in enumerate(cases):
            expected = np.random.default_rng(case["seed"]).uniform(lo, hi, size=(100, 4))
            np.testing.assert_array_equal(expected, observed[0][lane])
            opt = CausalOptimizer(model, seed=case["seed"])
            opt.reset((2 * (expected - lo) / (hi - lo) - 1).astype(np.float32), objective(expected))
            for generation in range(1, 4):
                proposal = opt.ask().double().numpy()
                physical = lo + (proposal + 1) * (hi - lo) / 2
                np.testing.assert_allclose(physical, observed[generation][lane], atol=5e-6, rtol=1e-6)
                opt.tell(torch.from_numpy(objective(physical)))
            self.assertEqual(rows[lane]["history_length"], 3)
            self.assertEqual(rows[lane]["FE"], opt.evaluations)
            self.assertEqual(rows[lane]["best_raw"], objective(winners[lane]))

    @unittest.skipUnless(os.getenv("OFM_ARCHIVE"), "requires frozen benchmark assets")
    def test_bbob_endpoint_and_old_init_hashes(self):
        import csv
        archive = Path(os.environ["OFM_ARCHIVE"])
        with (archive / "catalog/lowdim/runs_2OFM_233.csv").open(newline="") as stream:
            refs = [r for r in csv.DictReader(stream) if (r["suite"], r["dimension"], r["function"],
                    r["method"], r["repeat"]) in {("bbob", "10", "1", "OFM", "0"),
                                                  ("bbob", "10", "1", "OFM", "1")}]
        self.assertEqual(len(refs), 2)
        cases = [dict(suite="bbob", dimension=10, function=1, instance=1, repeat=int(r["repeat"]),
                      seed=int(r["seed"]), budget=10000) for r in refs]
        rows = lowdim.evaluate(tiny_model(), cases, assets=archive, cpus=2)
        for row, ref in zip(rows, refs):
            self.assertEqual(row["FE"], 10000)
            self.assertEqual(row["initial_sha256"], ref["initial_sha256"])
            self.assertEqual(row["initial_fitness_sha256"], ref["initial_fitness_sha256"])
            self.assertGreaterEqual(row["best_raw"], 79.48)

    @unittest.skipUnless(os.getenv("OFM_ASSETS") and os.getenv("OFM_ARCHIVE"), "requires asset bundle and baseline CSVs")
    def test_seven_archived_lowdim_suites(self):
        import csv
        from .catalog import load
        archive = Path(os.environ["OFM_ARCHIVE"])
        assets = Path(os.environ["OFM_ASSETS"])
        seen = set()
        # A800 is the target environment. The archived 233 and A800 native
        # initial fitness hashes themselves differ for CEC2022 and Protein.
        with (archive / "catalog/lowdim/runs_2OFM_A800.csv").open(newline="") as stream:
            for ref in csv.DictReader(stream):
                suite = ref["suite"]
                if suite in seen:
                    continue
                config, module = lowdim.backend(assets, suite in lowdim.REAL)
                fid, dim = int(ref["function"]), int(ref["dimension"])
                inst = int(ref["instance"]) if ref["instance"] else None
                prob = module.make_problem(config, suite, fid, inst, dim)
                x = np.random.default_rng(int(ref["seed"])).uniform(prob.lb, prob.ub, (100, dim))
                y = prob.eval(x)
                self.assertEqual(lowdim._digest(x), ref["initial_sha256"], suite)
                self.assertEqual(lowdim._digest(y), ref["initial_fitness_sha256"], suite)
                seen.add(suite)
        self.assertEqual(seen, lowdim.REAL | lowdim.SYNTHETIC)
        d70 = next(r for r in load() if r["suite"] == "bbob" and r["dimension"] == 70)
        cfg, module = lowdim.backend(assets, False)
        prob = module.make_problem(cfg, "bbob", d70["function"], d70["instance"], 70)
        self.assertEqual(cfg.seed_for(d70["function"], 1, 0), d70["seeds"][0])
        self.assertTrue(np.isfinite(prob.eval(np.zeros((1,70)))).all())

    @unittest.skipUnless(os.getenv("OFM_ARCHIVE"), "requires frozen control assets and simulator")
    def test_dmc_search_seed_replay(self):
        import json
        from . import control_sim
        archive = Path(os.environ["OFM_ARCHIVE"])
        assets = Path(os.environ.get("OFM_ASSETS", archive))
        specs = control_sim.install_paths(assets)
        task = next(t for t in specs.TASKS if t.id == "dmc_point_mass_easy")
        ref = json.loads((archive / "experiments/receipts/control18-base3115-20261128/rollouts"
                          / (task.id + ".json")).read_text())
        control_sim.initialize(assets, task.index)
        theta = np.random.default_rng(ref["point_seed"]).uniform(-1, 1, (1, task.dim))
        got = control_sim.episodes((theta, task.seeds()))
        np.testing.assert_allclose(got[0, :, 0], ref["returns"], rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(got[0, :, 1], ref["episode_lengths"])

if __name__ == "__main__":
    unittest.main()
