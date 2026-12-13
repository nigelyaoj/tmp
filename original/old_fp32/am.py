"""Frozen native FP32 inference, fixed batch16 and per-request CPU Gaussian RNG."""
import hashlib,json,os,queue,sys,time,traceback,types
from pathlib import Path
import numpy as np



ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'native'))

def dense_independent_dispatch(self,h,valid_mask=None,*,collect_stats=False):
    """Fallback: same routed experts, fixed GEMM shapes independent of co-batch peers.

    Inactive expert outputs get zero weight. This changes compute, not the MoE
    policy or selected routes. It is used only if sparse batching fails replay.
    """
    import torch
    from torch.nn import functional as F
    assert valid_mask is None and not collect_stats
    logits=F.linear(h.float(),self.router.weight.float())
    selected=torch.argsort(logits,dim=-1,descending=True,stable=True)[...,:self.top_k]
    weights=logits.gather(-1,selected).softmax(-1)
    combined=torch.zeros_like(h)
    for e,expert in enumerate(self.experts):
        gate=(weights*(selected==e)).sum(-1,keepdim=True)
        combined.add_(expert(h)*gate)
    return combined,None

class AM:
    def __init__(self, checkpoint, config):
        import torch
        from causal_population.config import ModelConfig
        from causal_population.model import CausalPopulationTransformer
        from grouped_moe import install_dispatch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.mha.set_fastpath_enabled(False)
        torch.use_deterministic_algorithms(True)
        cfg=ModelConfig(**json.loads(config.read_text()))
        assert (cfg.model_dim,cfg.population_size,cfg.moe_num_experts,cfg.moe_top_k)==(100,100,16,4)
        saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
        self.model=CausalPopulationTransformer(cfg)
        self.model.load_state_dict(saved['model'],strict=True)
        self.model=self.model.cuda().eval().requires_grad_(False)
        assert sum(p.numel() for p in self.model.parameters())==512088008
        assert not any(p.requires_grad for p in self.model.parameters())
        del saved
        install_dispatch(self.model)
        self.backend='native_grouped_sparse_fp32'

    def predict(self,requests):
        import torch
        n=len(requests);assert 1<=n<=16
        padded=list(requests)+[requests[-1]]*(16-n)
        x_np=np.stack([r[0] for r in padded])
        with torch.inference_mode():
            x=torch.from_numpy(x_np).cuda()
            y=torch.from_numpy(np.stack([r[1] for r in padded])).cuda()
            dims=torch.tensor([r[3] for r in padded],device='cuda',dtype=torch.long)
            pred=self.model(x[:,None],y[:,None],dims,use_cache=False,collect_moe_stats=False)
            mean,lv,scale=(pred[k][:,0].double().cpu().numpy() for k in ('relative_mean','relative_log_var','delta_scale'))
        answers=[]
        for i,(_,_,seed,_) in enumerate(padded[:n]):
            parent=x_np[i].astype(np.float64)
            noise=np.random.default_rng(int(seed)).standard_normal((100,100))
            raw=parent+scale[i][None,:]*(mean[i]+np.exp(.5*lv[i])*noise)
            repaired=np.where(raw < -1,.5*(parent-1),raw)
            repaired=np.where(raw > 1,.5*(parent+1),repaired).clip(-1,1).astype(np.float32)
            assert np.isfinite(repaired).all()
            answers.append(repaired)
        return answers


