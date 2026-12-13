from dataclasses import replace
import unittest

import torch

from bbob_history.fitness import population_fitness_features
from causal_population.config import ModelConfig
from causal_population.inference import CausalOptimizer
from causal_population.loss import accepted_gaussian_terms
from causal_population.model import CausalPopulationTransformer


class AliveSlots(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        cfg = ModelConfig(model_dim=6,d_model=32,n_heads=4,n_layers=2,population_size=100,
                          moe_num_experts=4,moe_top_k=2,rank_encoding='none',temporal_sdpa_fp32=True)
        self.model = CausalPopulationTransformer(cfg,activation_checkpointing=True)
        for head in (self.model.mean_head,self.model.log_var_head):
            torch.nn.init.normal_(head[-1].weight,std=.1)
        self.x = torch.rand(1,4,100,6)*1.6-.8
        self.y = torch.randn(1,4,100,dtype=torch.float64)
        self.dim = torch.tensor([6])
        self.alive = torch.ones(1,4,100,dtype=torch.bool)
        self.alive[:,2:,1::5] = False

    @torch.inference_mode()
    def test_fixed_slots_match_physically_compacted_independent_reference(self):
        m = self.model.eval()
        prefix = m(self.x[:,:2],self.y[:,:2],self.dim,use_cache=True)['cache']
        take = self.alive[0,2]
        compact = replace(prefix,population_size=int(take.sum()),
                          layers=tuple((k[take],v[take]) for k,v in prefix.layers))
        fixed = prefix
        for i in (2,3):
            x,y = self.x[:,i:i+1],self.y[:,i:i+1]
            a = m(x,y,self.dim,cache=fixed,use_cache=True,alive_mask=self.alive[:,i:i+1])
            b = m(x[:,:,take],y[:,:,take],self.dim,cache=compact,use_cache=True)
            for key in ('relative_mean','relative_log_var','pred_delta_mean','pred_delta_log_var'):
                torch.testing.assert_close(a[key][:,:,take],b[key],rtol=2e-5,atol=3e-6)
                self.assertEqual(int(a[key][:,:,~take].count_nonzero()),0)
            for key in ('delta_scale','population_scale_raw'):
                torch.testing.assert_close(a[key],b[key])
            fixed,compact = a['cache'],b['cache']
        with self.assertRaisesRegex(ValueError,'reactivated'):
            m(x,y,self.dim,cache=fixed,use_cache=True,alive_mask=torch.ones_like(self.alive[:,:1]))

    def test_all_live_and_poisoned_retired_gradients_with_dropout(self):
        m = self.model.train()
        accepted = torch.ones_like(self.alive)
        def replay(mask,poison):
            x,y = self.x.clone(),self.y.clone()
            delta = self.x*.01
            if poison:
                x[~mask],y[~mask],delta[~mask] = torch.nan,-torch.inf,torch.nan
            m.zero_grad(set_to_none=True)
            torch.manual_seed(953)
            pred = m(x,y,self.dim,alive_mask=mask)
            total,n,terms = accepted_gaussian_terms(pred,delta,accepted,self.dim,alive_mask=mask)
            stats = pred['moe_stats']
            objective = total/n + .001*stats['z_sum'].sum()/stats['token_count'].sum()
            objective.backward()
            grads = [p.grad.clone() for p in m.parameters()]
            self.assertTrue(all(g.isfinite().all() for g in grads))
            live = self.alive.numel() if mask is None else int(mask.sum())
            self.assertTrue((stats['token_count'] == live).all())
            self.assertEqual(int(n),live*6)
            self.assertEqual(int(terms['accepted_rows']),live)
            self.assertGreater(float(grads[-1].abs().sum()),0)
            return [objective.detach(),*grads]
        for first,second in [(replay(None,False),replay(torch.ones_like(self.alive),False)),
                             (replay(self.alive,False),replay(self.alive,True))]:
            for a,b in zip(first,second):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

    @torch.inference_mode()
    def test_packed_restarts_and_empty_tail(self):
        m = self.model.eval()
        alive = self.alive.clone()
        alive[0,0] = self.alive[0,-1]
        alive[0,1] = True
        alive[0,3] = False
        valid = torch.tensor([[True,True,True,False]])
        seg = torch.tensor([[0,1,1,-1]])
        a = m(self.x,self.y,self.dim,alive_mask=alive,valid_mask=valid,
              segment_ids=seg,collect_moe_stats=True)
        b = m(self.x[:,1:3],self.y[:,1:3],self.dim,alive_mask=alive[:,1:3])
        torch.testing.assert_close(a['relative_mean'][:,1:3],b['relative_mean'],rtol=2e-5,atol=3e-6)
        self.assertEqual(int(a['relative_mean'][:,3].count_nonzero()),0)
        self.assertTrue((a['moe_stats']['token_count'] == alive.sum()).all())
        with self.assertRaisesRegex(ValueError,'reactivated'):
            m(self.x,self.y,self.dim,alive_mask=alive,valid_mask=valid)
        with self.assertRaisesRegex(ValueError,'two live'):
            m(self.x,self.y,self.dim,alive_mask=torch.zeros_like(alive))

    @torch.inference_mode()
    def test_policy_feedback_ties_and_fe(self):
        m = self.model.eval()
        p = CausalOptimizer(m)
        y = torch.ones(100,dtype=torch.float64)
        p.reset(self.x[0,0],y)
        a = p.ask()
        with self.assertRaises(RuntimeError):
            p.shrink_to(80)
        with self.assertRaises(ValueError):
            p.tell(y[:80])
        p.tell(y)
        mask = p.shrink_to(80)
        self.assertTrue(mask[:80].all() and not mask[80:].any())
        self.assertEqual(len(p.ask()),80)
        result = p.tell(y[:80])
        self.assertEqual(result.evaluations,280)
        torch.testing.assert_close(result.slot_indices,torch.arange(80))
        self.assertEqual(a.shape,(100,6))
        with self.assertRaises(ValueError):
            p.shrink_to(81)
        p.reset(self.x[0,0],y,alive_mask=mask)
        self.assertEqual(p.evaluations,80)
        self.assertEqual(len(p.ask()),80)

    def test_masked_fitness_ties_and_float64_range(self):
        y = torch.tensor([[2e299, float('nan'), -2e299, 2e299]],dtype=torch.float64)
        alive = torch.tensor([[True,False,True,True]])
        f = population_fitness_features(y,clip=8.,alive_mask=alive)
        expected = torch.tensor([[.5,2**-.5],[0.,0.],[0.,-2**.5],[.5,2**-.5]])
        torch.testing.assert_close(f[0],expected)


if __name__ == '__main__':
    unittest.main()
