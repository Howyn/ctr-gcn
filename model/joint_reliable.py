"""Reliability-gated Mamba-1. Keep D*u and the output gate independent of trust."""
import torch
from torch import nn
from torch.nn import functional as F

from model.joint_asu import recurrent_terms
from model.joint_asu_v2 import Model as Base, correct, scan_confidence
from model.mamba_frame_state import prepare_scan


def reference(u, dt, A, B, C, gain, trace=None):
    """Direct convex update in FP32. Also the oracle for the accelerated path."""
    h = u.new_zeros(u.size(0), *A.shape)
    output, states = [], []
    for value, step, write, read, g in zip(*(x.unbind(-1) for x in (u, dt, B, C, gain))):
        decay = torch.exp(step.unsqueeze(-1) * A)
        candidate = decay*h + (step*value).unsqueeze(-1)*write.unsqueeze(1)
        h = torch.lerp(h, candidate, g.unsqueeze(-1))
        output.append((h*read.unsqueeze(1)).sum(-1))
        if trace is not None:
            states.append(h)
    if trace is not None:
        trace.append(torch.stack(states, dim=1))
    return torch.stack(output, dim=-1)


def xyz_prior(model, x, *, cue='fixed'):
    """Exact fixed XYZ control from V2, including the per-person confidence blend."""
    n, _, t, v, m = x.shape
    p = x.permute(0, 4, 2, 3, 1).contiguous().float()
    if cue not in ('fixed', 'bone', 'motion'):
        raise ValueError(cue)
    r = model.consistency(p, cue)
    active = (p.abs().sum((-1, -2)) > 0).float()[..., None].expand_as(r)
    r = .75*r + .25*r.mean(-1, keepdim=True)
    r = r.transpose(2, 3).reshape(n*m*v, 1, t)
    active = active.transpose(2, 3).reshape(n*m*v, 1, t)
    q = correct(p.permute(0, 1, 3, 4, 2).reshape(-1, 3, t), r, active)
    return q.view(n, m, v, 3, t).permute(0, 3, 4, 2, 1), r, active


def gated_scan(m, fields, gain, kernel, trace=None):
    delta, _, A = recurrent_terms(m, fields, None)
    u, _, b, c, z = fields
    tensors = [x.float().contiguous() for x in (u, delta, A, b, c, gain)]
    if trace is not None:
        # Explicit diagnostic states before the readout map.
        with torch.no_grad():
            reference(*tensors, trace=trace)
    y = kernel(*tensors)
    y = (y + m.D.float()[None, :, None]*u.float()) * F.silu(z.float())
    return m.out_proj(y.transpose(1, 2).to(u.dtype))


class Model(Base):
    def __init__(self, num_class=60, kernel=reference):
        super().__init__(num_class)
        self.consistency.requires_grad_(False)
        self.kernel = kernel
        self.strength = nn.ParameterList([
            nn.Parameter(torch.zeros(1, b.mamba.D.numel(), 1)) for b in self.blocks])

    def forward(self, x, mode='reliable', trace=None):
        if mode not in ('reliable', 'gate_off'):
            raise ValueError(mode)
        n, _, t, v, m = x.shape
        with torch.autocast(x.device.type, enabled=False):
            xyz, r, active = xyz_prior(self, x)
        p = xyz.permute(0, 4, 3, 1, 2).contiguous()
        y = self.input_bn(p.view(n, -1, t)).view(n*m, v, 3, t).permute(0, 2, 3, 1).contiguous()
        for i, block in enumerate(self.blocks):
            if i:
                y = F.avg_pool2d(y, (2, 1))
                support = F.avg_pool1d(active, 2)
                r = torch.where(support > 0, F.avg_pool1d(r*active, 2)/support.clamp_min(.5), 1.)
                active = (support > 0).float()
            y = block.spatial(y)
            _, c, length, _ = y.shape
            tokens = y.permute(0, 3, 2, 1).reshape(-1, length, c)
            fields = prepare_scan(block.mamba, block.norm(tokens))
            with torch.autocast(x.device.type, enabled=False):
                trust = scan_confidence(block.mamba, r, active).clamp(0, 1)
                gain = 1. - self.strength[i].sigmoid() * (1. - trust) * active
                if mode == 'gate_off':
                    # Keep the same scan kernel and precision for both predictions.
                    gain = torch.ones_like(gain)
            out = gated_scan(block.mamba, fields, gain, self.kernel, trace if i == 0 else None)
            y = (tokens + out).reshape(n*m, v, length, c).permute(0, 3, 2, 1).contiguous()
            y = F.silu(block.bn(y))
        return self.fc(y.mean((2, 3)).reshape(n, m, -1).mean(1))
