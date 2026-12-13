"""Fused expert input packing with FP32 token-gradient accumulation.

Expert GEMMs, dropout, gating and expert summation retain the native operations.
This is a dispatch optimization, not a grouped-GEMM implementation.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, ORDER, Y, ROWS, WIDTH:tl.constexpr, K:tl.constexpr,
          BM:tl.constexpr, BN:tl.constexpr):
    r=tl.program_id(0)*BM+tl.arange(0,BM)
    c=tl.program_id(1)*BN+tl.arange(0,BN)
    token=tl.load(ORDER+r,r<ROWS,other=0)//K
    value=tl.load(X+token[:,None]*WIDTH+c[None,:],(r[:,None]<ROWS)&(c[None,:]<WIDTH),other=0)
    tl.store(Y+r[:,None]*WIDTH+c[None,:],value,(r[:,None]<ROWS)&(c[None,:]<WIDTH))


@triton.jit
def _unpack_gradient(DY, INVERSE, SLOTS, DX, TOKENS, WIDTH:tl.constexpr,
                     K:tl.constexpr, BM:tl.constexpr, BN:tl.constexpr):
    r=tl.program_id(0)*BM+tl.arange(0,BM)
    c=tl.program_id(1)*BN+tl.arange(0,BN)
    total=tl.full((BM,BN),0,tl.float32)
    for j in range(K):
        slot=tl.load(SLOTS+r*K+j,r<TOKENS,other=0)
        packed=tl.load(INVERSE+r*K+slot,r<TOKENS,other=0)
        value=tl.load(DY+packed[:,None]*WIDTH+c[None,:],(r[:,None]<TOKENS)&(c[None,:]<WIDTH),other=0)
        total=total+value.to(tl.float32)
    tl.store(DX+r[:,None]*WIDTH+c[None,:],total,(r[:,None]<TOKENS)&(c[None,:]<WIDTH))


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx,tokens,order,selected):
        if tokens.dtype!=torch.float32 or not tokens.is_cuda or not tokens.is_contiguous():
            raise ValueError('Packed dispatch expects contiguous CUDA FP32 expert input')
        m,w=tokens.shape;k=selected.shape[1]
        inverse=torch.empty_like(order)
        inverse.scatter_(0,order,torch.arange(order.numel(),device=order.device))
        # Native autograd visits expert branches in reverse execution order.
        descending_slots=selected.argsort(dim=1,descending=True).contiguous()
        ctx.save_for_backward(inverse,descending_slots)
        ctx.shape=(m,w,k)
        out=torch.empty((order.numel(),w),device=tokens.device,dtype=torch.bfloat16)
        if m:
            _pack[(triton.cdiv(order.numel(),16),triton.cdiv(w,128))](tokens,order,out,order.numel(),w,k,16,128,num_warps=4)
        return out

    @staticmethod
    def backward(ctx,grad):
        inverse,slots=ctx.saved_tensors;m,w,k=ctx.shape
        out=torch.empty((m,w),device=grad.device,dtype=torch.float32)
        if m:
            _unpack_gradient[(triton.cdiv(m,16),triton.cdiv(w,128))](grad.contiguous(),inverse,slots,out,m,w,k,16,128,num_warps=4)
        return out,None,None


def dispatch(tokens,order,selected):
    if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda')!=torch.bfloat16:
        raise ValueError('Packed dispatch requires BF16 autocast')
    return _Dispatch.apply(tokens,order,selected)
