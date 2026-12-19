"""Optional fused convex recurrence for CUDA. Checked against PyTorch before use."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(U, DT, A, B, C, G, Y, H, length, D: tl.constexpr, SAVE: tl.constexpr):
    # One program per sequence and 16-channel group. Fixed Mamba state size 16.
    s = tl.program_id(0)
    d = tl.program_id(1)*16 + tl.arange(0, 16)
    n = tl.arange(0, 16)
    a = tl.load(A + d[:,None]*16 + n[None,:])
    h = tl.full((16, 16), 0., tl.float32)
    for t in range(0, length):
        idx = s*length + t
        off = idx*D + d
        step = tl.load(DT + off)
        x = tl.load(U + off)
        g = tl.load(G + off)
        b = tl.load(B + idx*16 + n)
        c = tl.load(C + idx*16 + n)
        if SAVE:
            tl.store(H + off[:,None]*16 + n[None,:], h)
        candidate = tl.exp(step[:,None]*a)*h + (step*x)[:,None]*b[None,:]
        h = h + g[:,None]*(candidate-h)
        tl.store(Y + off, tl.sum(h*c[None,:], axis=1))


@triton.jit
def _backward(U, DT, A, B, C, G, H, DY, DU, DDT, DA, DB, DC, DG, length, D: tl.constexpr):
    s = tl.program_id(0)
    group = tl.program_id(1)
    d = group*16 + tl.arange(0, 16)
    n = tl.arange(0, 16)
    aa = d[:,None]*16 + n[None,:]
    a = tl.load(A + aa)
    da = tl.full((16, 16), 0., tl.float32)
    dh = tl.full((16, 16), 0., tl.float32)
    for k in range(0, length):
        idx = (s+1)*length - 1 - k
        off = idx*D + d
        step = tl.load(DT + off)
        x = tl.load(U + off)
        g = tl.load(G + off)
        b = tl.load(B + idx*16 + n)
        c = tl.load(C + idx*16 + n)
        prev = tl.load(H + off[:,None]*16 + n[None,:])
        decay = tl.exp(step[:,None]*a)
        retained = decay*prev
        diff = retained + (step*x)[:,None]*b[None,:] - prev
        h = prev + g[:,None]*diff
        dy = tl.load(DY + off)
        adj = dh + dy[:,None]*c[None,:]
        dcand = adj*g[:,None]
        dxdt = tl.sum(dcand*b[None,:], axis=1)
        tl.store(DG + off, tl.sum(adj*diff, axis=1))
        tl.store(DU + off, dxdt*step)
        tl.store(DDT + off, dxdt*x + tl.sum(dcand*retained*a, axis=1))
        # Per-group partial derivatives avoid atomics on B and C.
        slot = idx*D + group*16 + n
        tl.store(DB + slot, tl.sum(dcand*(step*x)[:,None], axis=0))
        tl.store(DC + slot, tl.sum(h*dy[:,None], axis=0))
        da += dcand*retained*step[:,None]
        dh = adj + dcand*(decay-1.)
    tl.atomic_add(DA + aa, da)


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, dt, A, B, C, gain, save):
        s, d, length = u.shape
        if d % 16 or A.shape != (d, 16) or B.shape != (s, 16, length) or C.shape != B.shape:
            raise ValueError('Unsupported selective state shape.')
        u, dt, B, C, gain = [v.transpose(1,2).contiguous() for v in (u, dt, B, C, gain)]
        out = torch.empty_like(u)
        h = u.new_empty((s, length, d, 16)) if save else out
        _forward[(s, d//16)](u, dt, A, B, C, gain, out, h, length, d, save, num_warps=1)
        if save:
            ctx.save_for_backward(u, dt, A, B, C, gain, h)
        return out.transpose(1,2)

    @staticmethod
    def backward(ctx, grad):
        u, dt, A, B, C, gain, h = ctx.saved_tensors
        s, length, d = u.shape
        du, ddt, db, dc, dg = (torch.empty_like(u) for _ in range(5))
        da = torch.zeros_like(A)
        dy = grad.transpose(1,2).contiguous()
        _backward[(s, d//16)](u, dt, A, B, C, gain, h, dy, du, ddt, da, db, dc, dg,
                               length, d, num_warps=1)
        db, dc = [v.view(s, length, d//16, 16).sum(2) for v in (db, dc)]
        return (du.transpose(1,2), ddt.transpose(1,2), da, db.transpose(1,2),
                dc.transpose(1,2), dg.transpose(1,2), None)


def fused(*args):
    if any(not v.is_cuda or v.dtype != torch.float32 or not v.is_contiguous() for v in args):
        raise ValueError('Expected contiguous FP32 CUDA inputs.')
    u, dt, _, _, _, gain = args
    if u.shape != dt.shape or u.shape != gain.shape:
        raise ValueError('Gate and step must align with the input.')
    return _Scan.apply(*args, torch.is_grad_enabled())
