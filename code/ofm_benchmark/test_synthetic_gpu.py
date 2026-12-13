"""Validate the paired synthetic scorer. Set OFM_ASSETS and OFM_TEST_DEVICE=cuda:0 for CUDA tests."""
from collections import Counter
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from causal_population.config import ModelConfig
from causal_population.model import CausalPopulationTransformer
from . import catalog, lowdim
from .lowcontrol_test import tiny_model
from .synthetic_gpu import make_scorer


class DeviceRollout(unittest.TestCase):
    def test_host_only_scores_initial_population(self):
        # Use an exact objective so both execution paths must pick the same parents and winners.
        torch.set_num_threads(1)
        model = tiny_model()
        cases = [dict(seed=seed, budget=700, dimension=4) for seed in (3, 13)]
        snapshots = []

        def host(points):
            snapshots.append(points.copy())
            return points[..., 0].copy()

        def device(points):
            self.assertEqual(points.dtype, torch.float64)
            return points[..., 0].contiguous()

        expected, winners = lowdim.rollout(model, cases, -4., 7., host)
        snapshots.clear()
        actual, device_winners = lowdim.rollout(model, cases, -4., 7., host, score_device=device)
        self.assertEqual(len(snapshots), 1)
        np.testing.assert_array_equal(winners, device_winners)
        for cpu, gpu in zip(expected, actual):
            self.assertEqual(gpu["initial_fe"], 100)
            self.assertEqual(gpu["gpu_fe"], 600)
            for key, value in cpu.items():
                self.assertEqual(gpu[key], value, key)


@unittest.skipUnless(os.getenv("OFM_ASSETS"), "requires installed objective assets")
class FrozenObjectives(unittest.TestCase):
    def setUp(self):
        self.assets = Path(os.environ["OFM_ASSETS"]).resolve()
        self.device = torch.device(os.environ.get("OFM_TEST_DEVICE", "cpu"))
        torch.set_num_threads(1)

    def test_all_211_paired_scores_and_selection(self):
        cfg, module = lowdim.backend(self.assets, False)
        stats = Counter()
        worst_ratio = 0.0
        for repeats in catalog.cases(catalog.load(), "synthetic"):
            case = repeats[0]
            suite, fid, dim, inst = (case[k] for k in ("suite", "function", "dimension", "instance"))
            with self.subTest(suite=suite, function=fid, dimension=dim):
                ref = module.make_problem(cfg, suite, fid, inst, dim)
                rng = np.random.default_rng(case["seed"])
                points = rng.uniform(ref.lb, ref.ub, (2, 100, dim))
                parent, child = points
                parent[0], parent[1] = ref.lb, ref.ub
                child[:10] = parent[:10]
                child[10:30] = np.nextafter(parent[10:30], ref.ub)
                expected = np.stack([ref.eval(rows.copy()) for rows in points])
                scorer = make_scorer(self.assets, suite, fid, dim, inst, self.device)
                scores = scorer(torch.as_tensor(points, device=self.device)).cpu().numpy()
                tol = 1e-10 + 1e-10 * abs(expected - ref.optimum)
                ratios = np.abs(expected - scores) / tol
                self.assertTrue(np.all(ratios <= 1), float(ratios.max()))
                worst_ratio = max(worst_ratio, float(ratios.max()))
                flipped = (expected[1] <= expected[0]) != (scores[1] <= scores[0])
                resolved = abs(expected[1] - expected[0]) > tol.sum(axis=0)
                self.assertFalse(np.any(flipped & resolved))
                stats.update(configs=1, points=scores.size, pairs=flipped.size,
                             near_tie_flips=int(flipped.sum()))
        print(json.dumps(dict(stats, max_error_over_tolerance=worst_ratio, device=str(self.device))), flush=True)
        self.assertEqual(stats["configs"], 211)

    def test_full_budget_each_suite(self):
        if self.device.type != "cuda":
            self.skipTest("set OFM_TEST_DEVICE=cuda:0 to compare both production entry points")
        torch.manual_seed(123)
        cfg = ModelConfig(model_dim=30, d_model=32, n_heads=4, n_layers=2, population_size=100,
                          moe_num_experts=4, moe_top_k=2, rank_encoding="none", temporal_sdpa_fp32=True)
        model = CausalPopulationTransformer(cfg).eval().to(self.device)
        model.inference_amp_dtype = "bf16"
        completed = set()
        for repeats in catalog.cases(catalog.load(), "synthetic"):
            c = repeats[0]
            suite = c["suite"]
            if suite in completed or c["dimension"] != (30 if suite == "cec2026" else 10) or c["function"] != 1:
                continue
            completed.add(suite)
            with self.subTest(suite=suite):
                cases = repeats[:2]
                cpu = lowdim.evaluate(model, cases, assets=self.assets, cpus=2, synthetic_backend="cpu")
                cuda = lowdim.evaluate(model, cases, assets=self.assets, cpus=2, synthetic_backend="cuda")
                for a, b in zip(cpu, cuda):
                    for key in ("initial_sha256", "initial_fitness_sha256", "noise_seed", "FE", "history_length"):
                        self.assertEqual(a[key], b[key], key)
                    self.assertEqual((b["FE"], b["initial_fe"], b["gpu_fe"], b["diagnostic_fe"]),
                                     (10_000, 100, 9_900, 1))
                    self.assertEqual(b["objective_backend"], "cuda_fp64")
                    reference = b["cpu_winner_raw"]
                    self.assertLessEqual(abs(b["best_raw"] - reference), 1e-10 + 1e-10 * abs(reference - b["optimum"]))
                print(json.dumps(dict(suite=suite, cpu=[a["best_raw"] for a in cpu],
                                      cuda=[b["best_raw"] for b in cuda])), flush=True)
        self.assertEqual(completed, lowdim.SYNTHETIC)


if __name__ == "__main__":
    unittest.main()
