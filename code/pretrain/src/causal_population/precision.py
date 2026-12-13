"""One precision policy for training, probes and checkpoint-based inference."""
import torch
from collections import Counter


def configure_precision(amp_dtype):
    if amp_dtype not in {'float32', 'bf16'}:
        raise ValueError('Unsupported precision')
    # FP32 islands (temporal SDPA, router, loss) remain FP32 in either mode.
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {'amp_dtype': amp_dtype, 'matmul_allow_tf32': False,
            'cudnn_allow_tf32': False,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'fitness_dtype': 'float64'}


def audit_fp32_modules(model):
    """Metadata-only smoke hooks; no tensor values, RNG or graph changes."""
    calls = Counter()
    def check(module, inputs, output):
        def walk(value):
            if isinstance(value, torch.Tensor):
                if value.is_floating_point() and value.dtype != torch.float32:
                    raise RuntimeError(f'Strict FP32 module received/emitted {value.dtype}')
            elif isinstance(value, (tuple, list)):
                for item in value: walk(item)
        walk(inputs); walk(output)
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError('TF32 was re-enabled during strict FP32 execution')
        calls[type(module).__name__] += 1
    handles = [m.register_forward_hook(check) for m in model.modules()
               if isinstance(m, (torch.nn.Linear, torch.nn.LayerNorm, torch.nn.GELU, torch.nn.MultiheadAttention))]
    return calls, handles


def audit_hybrid_modules(model):
    """Smoke-only dtype assertions; inspect metadata without touching RNG."""
    calls = Counter()
    def check_linear(module, inputs, output):
        if output.dtype != torch.bfloat16:
            raise RuntimeError(f'BF16 backbone output has dtype {output.dtype}')
        if module.weight.dtype != torch.float32:
            raise RuntimeError('Master parameter precision changed')
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError('TF32 must remain disabled')
        calls['bf16_linear'] += 1
    handles = []
    for block in model.blocks:
        for name in ['q', 'k', 'v', 'out']:
            handles.append(getattr(block.temporal_attention, name).register_forward_hook(check_linear))
        for expert in block.ffn.experts:
            handles.append(expert[0].register_forward_hook(check_linear))
            handles.append(expert[3].register_forward_hook(check_linear))
    return calls, handles


class QKNormProbe:
    """RNG-free fixed-validation diagnostics, outside the training graph."""
    def __init__(self, model):
        self.values = {}
        self.handles = []
        for i, block in enumerate(model.blocks):
            head_dim = block.temporal_attention.head_dim
            for kind in ('q', 'k'):
                def observe(module, inputs, output, key=(str(i), kind), d=head_dim):
                    with torch.no_grad():
                        norm = output.detach().float().reshape(-1, d).norm(dim=-1).double()
                        value = torch.stack((norm.sum(), norm.square().sum(), norm.new_tensor(norm.numel()), norm.max()))
                        if key in self.values:
                            previous = self.values[key]
                            value[:3] += previous[:3]
                            value[3] = torch.maximum(value[3], previous[3])
                        self.values[key] = value
                self.handles.append(getattr(block.temporal_attention, kind).register_forward_hook(observe))

    def close(self):
        for handle in self.handles: handle.remove()
        self.handles.clear()
        result = {}
        for (layer, kind), value in self.values.items():
            total, squared, count, maximum = value.tolist()
            result.setdefault(layer, {})[kind] = {'mean': total/max(count,1),
                  'rms': (squared/max(count,1))**.5, 'max': maximum, 'count': int(count)}
        return result
