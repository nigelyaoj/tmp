"""Locate the first batch-dependent operator on identical archived inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from causal_population.inference import load_policy
from ofm_benchmark.catalog import cases, load
from ofm_benchmark.highdim_reference import predict, search
from ofm_benchmark.highdim_backends import objective


def metric(a: np.ndarray, b: np.ndarray) -> dict:
    error = np.abs(a.astype(np.float64)-b.astype(np.float64))
    return dict(changed=int(np.count_nonzero(error)), count=int(error.size),
                max_abs=float(error.max()), rms=float(np.sqrt(np.mean(error**2))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, config = load_policy(args.checkpoint, device="cuda:0")
    group = next(g for g in cases(load(), "highdim")
                 if (g[0]["suite"],g[0]["function"],g[0]["dimension"]) == ("bbob",1,500))
    requests = []
    with objective(args.assets,"bbob",1,1,500,torch.device("cuda:0")) as (p,_):
        for case in group:
            s = search(case,p.lower_bounds,p.upper_bounds)
            initial = next(s)
            parents = s.send(p.eval_many(initial))
            requests.append(s.send(p.eval_many(parents)))
    first = model.blocks[0]
    modules = {name: module for name,module in first.named_modules() if name in {
        "population_norm", "population_attention", "temporal_norm", "temporal_attention.q",
        "temporal_attention.k", "temporal_attention.v", "temporal_attention.out",
        "temporal_attention", "ffn_norm", "ffn"}}
    original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    records = []
    for reduced in (original, False):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
        trials = {}
        for batch in (2,20):
            captured: dict[str,list[np.ndarray]] = {name:[] for name in modules}
            captured.update(router_logits=[], router_selected=[])
            expert_rows, expert_values = [], {name:[] for name in ("input", "linear1", "gelu", "linear2", "gate")}
            current = {}
            handles = []
            for name,module in modules.items():
                def hook(module, inputs, output, key=name):
                    value = output[0] if isinstance(output,tuple) else output
                    captured[key].append(value.detach().float().cpu().numpy())
                handles.append(module.register_forward_hook(hook))
            def router_input(module, inputs):
                with torch.autocast("cuda",enabled=False):
                    logits = F.linear(inputs[0].reshape(-1,model.config.d_model).float(),
                                      module.router.weight.float())
                    selected = torch.argsort(logits,dim=-1,descending=True,stable=True)[:,:module.top_k]
                captured["router_logits"].append(logits.detach().cpu().numpy())
                captured["router_selected"].append(selected.detach().cpu().numpy())
                token, slot = torch.where(selected == 0)
                current["rows"] = token.detach().cpu().numpy()+start*100
                with torch.autocast("cuda",enabled=False):
                    gate = logits.gather(1,selected).softmax(-1)[token,slot]
                expert_values["gate"].append(gate.to(torch.bfloat16).float().cpu().numpy()[:,None])
            handles.append(first.ffn.register_forward_pre_hook(router_input))
            def expert_input(module, inputs):
                expert_rows.append(current["rows"])
                expert_values["input"].append(inputs[0].detach().float().cpu().numpy())
            handles.append(first.ffn.experts[0].register_forward_pre_hook(expert_input))
            for index,name in ((0,"linear1"),(1,"gelu"),(3,"linear2")):
                def expert_hook(module,inputs,output,key=name):
                    expert_values[key].append(output.detach().float().cpu().numpy())
                handles.append(first.ffn.experts[0][index].register_forward_hook(expert_hook))
            children = []
            try:
                for start in range(0,20,batch):
                    children.extend(predict(model,requests[start:start+batch]))
            finally:
                for h in handles: h.remove()
            trials[batch] = {name:np.concatenate(values,axis=0) for name,values in captured.items()}
            trials[batch]["children"] = np.stack(children)
            ids = np.concatenate(expert_rows)
            for name,values in expert_values.items():
                joined = np.concatenate(values)
                restored = np.zeros((2000,joined.shape[-1]),dtype=np.float32)
                restored[ids] = joined
                trials[batch]["expert0_"+name] = restored
        record = dict(bf16_reduced_precision_reduction=reduced,
                      comparisons={name:metric(trials[2][name],trials[20][name]) for name in trials[2]})
        records.append(record)
        print(json.dumps(record),flush=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
    args.out.write_text(json.dumps(dict(config=config.model.__dict__,tests=records),indent=2))


if __name__ == "__main__":
    main()
