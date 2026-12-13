import unittest
import numpy as np

from ofm_benchmark.highdim import Proposal, balanced_groups, predict, run_cases


class Sphere:
    def __init__(self, d):
        self.lower_bounds = np.full(d, -5.)
        self.upper_bounds = np.full(d, 5.)
        self.evaluations = 0

    def eval_many(self, x):
        self.evaluations += len(x)
        return (x ** 2).sum(axis=1)


class TestHighDim(unittest.TestCase):
    def test_groups_and_counted_pairwise_repeats(self):
        rng = np.random.default_rng(123)
        groups = balanced_groups(905, rng)
        self.assertEqual(sorted(map(len, groups)), [90]*5 + [91]*5)
        self.assertTrue(np.array_equal(np.sort(np.concatenate(groups)), np.arange(905)))
        new_groups = balanced_groups(905, rng)
        self.assertFalse(np.array_equal(groups[0], new_groups[0]))
        cases = [dict(seed=s, dimension=905, budget=4400) for s in [17, 31]]
        def propose(rs):
            return [r.parent * .8 for r in rs]
        p = Sphere(905)
        together = run_cases(cases, [p, p], propose)
        separate = [run_cases([c], [Sphere(905)], propose)[0] for c in cases]
        self.assertEqual(together, separate)
        self.assertEqual(p.evaluations, 2 * 4400)
        for result in together:
            self.assertEqual(result["FE"], result["initial_fe"] + result["parent_fe"] + result["child_fe"])
            self.assertEqual(result["parent_fe"] - result["child_fe"], 100)

    def test_native_h1_resets_and_padded_noise(self):
        import torch
        from causal_population.config import ModelConfig
        from causal_population.model import CausalPopulationTransformer
        torch.manual_seed(33)
        model = CausalPopulationTransformer(ModelConfig(model_dim=100, d_model=32, n_heads=4,
                   n_layers=1, rank_encoding="none", temporal_sdpa_fp32=True, moe_num_experts=2)).eval()
        model.inference_amp_dtype = "bf16"
        requests = []
        for d in (90, 91, 100):
            x = np.random.default_rng(d).uniform(-5, 5, (100, d))
            requests.append(Proposal(x, (x*x).sum(1), np.full(d, -5.), np.full(d, 5.), 23))
        captured = []
        def capture(module, args, kwargs, result):
            captured.append((args, kwargs, {k: result[k].detach() for k in ("relative_mean","relative_log_var","delta_scale")}))
        hook = model.register_forward_hook(capture, with_kwargs=True)
        try:
            actual = predict(model, requests)
        finally:
            hook.remove()
        (x, y, dims), kwargs, pred = captured[0]
        self.assertIs(kwargs["use_cache"], False)
        self.assertEqual(x.shape, (3, 1, 100, 100))
        for i, req in enumerate(requests):
            d = int(dims[i])
            np.testing.assert_array_equal(y[i,0].numpy(), req.fitness)
            p = x[i,0].double().numpy()
            eps = np.random.default_rng(req.seed).standard_normal((100, 100))
            delta = pred["relative_mean"][i,0].double().numpy() + (
                np.exp(pred["relative_log_var"][i,0].double().numpy() * .5) * eps)
            z = p + pred["delta_scale"][i,0].double().numpy() * delta
            z = np.where(z < -1, (p - 1) / 2, np.where(z > 1, (p + 1) / 2, z))
            expected = -5. + (1. + z[:, :d].astype("float32").astype("float64")) * 5.
            np.testing.assert_array_equal(actual[i], expected)


if __name__ == '__main__':
    unittest.main()
