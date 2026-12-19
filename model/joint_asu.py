"""Joint-wise CTR-GC / Mamba-1 for the NTU noise pilot (offline clips)."""

import torch
from torch import nn
from torch.nn import functional as F

from graph.ntu_rgb_d import Graph, inward
from model.ctrgcn import unit_gcn
from model.mamba_frame_state import prepare_scan


def body_scale(p):
    """Median spine base to spine shoulder distance, N,M,T,V,3 -> N,M,1,1."""
    length = (p[..., 0, :] - p[..., 20, :]).norm(dim=-1)
    return length.masked_fill(length < 1e-5, torch.nan).nanmedian(-1).values.nan_to_num(
        nan=1.).clamp_min(1e-4)[..., None, None]


class Consistency(nn.Module):
    """Bone deviations and motion curvature computed on unnormalized input XYZ."""

    def __init__(self):
        super().__init__()
        edges = torch.tensor(inward)
        incidence = F.one_hot(edges, 25).sum(1).float()
        self.register_buffer('edges', edges.T.contiguous())
        self.register_buffer('incident_mean', incidence / incidence.sum(0))
        # Bounded correction to a fixed geometric prior. No anomaly labels.
        self.adjust = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, p, mode):
        scale = body_scale(p)
        valid = p.abs().sum((-1, -2)) > 0
        a, b = self.edges
        length = (p.index_select(3, a) - p.index_select(3, b)).norm(dim=-1)
        median = length.masked_fill(~valid[..., None], torch.nan).nanmedian(2, keepdim=True)
        typical = median.values.nan_to_num()
        # Stabilize short finger bones and ignore unavailable actor frames.
        bone = (length - typical).abs() / torch.maximum(typical, .15 * scale)
        spatial = (bone @ self.incident_mean) / .30
        curvature = (p[:, :, 1:-1] - .5 * (p[:, :, :-2] + p[:, :, 2:])).norm(dim=-1)
        adjacent = valid[:, :, :-2] & valid[:, :, 1:-1] & valid[:, :, 2:]
        motion = F.pad(curvature * adjacent[..., None], (0, 0, 1, 1)) / (.12 * scale)
        if mode == 'bone':
            motion = torch.zeros_like(motion)
        if mode == 'motion':
            spatial = torch.zeros_like(spatial)
        # Fast movement alone is weaker evidence than a simultaneous bone deviation.
        penalty = spatial.square() + .15 * motion.square() + spatial * motion
        if mode in ('full', 'write'):
            cues = torch.stack((spatial, motion), -1).log1p()
            penalty = penalty * self.adjust(cues).squeeze(-1).tanh().exp()
        return torch.where(valid[..., None], 1 / (1 + penalty), 1.)


def steps(delta, reliability, write_only=False):
    """delta: [person*joint, channels, time]; r: [person*joint, 1, time]."""
    if reliability is None:
        return delta, delta
    write = delta * reliability
    if write_only:
        return delta, write
    # Weighted mean of +/- 2 neighbours, excluding self. No support -> keep step.
    def neighbours(tensor):
        return F.avg_pool1d(tensor, 5, 1, 2) * 5 - tensor

    mass = neighbours(reliability)
    reference = torch.where(mass > 1e-4, neighbours(write) / mass.clamp_min(1e-4), delta)
    history = write + (1 - reliability) * reference.clamp_min(0)
    return history, write


def recurrent_terms(mamba, inputs, r, write_only=False):
    delta = F.softplus(inputs.step_logits.float() + mamba.dt_proj.bias.float()[None, :, None])
    hist, write = steps(delta, r, write_only)
    return hist, write, -mamba.A_log.float().exp()


def joint_scan(mamba, inputs, r, write_only=False, *, direct=None):
    """Choose separate history/write steps while using the stock CUDA kernel."""
    u = inputs.current
    hist, write, A = recurrent_terms(mamba, inputs, r, write_only)
    # Kernel writes hist*B*source. Scale source per channel, never D*u or z.
    source = u if r is None else (u * (write / hist.clamp_min(1e-20))).to(u.dtype)
    return scan_terms(mamba, inputs, source, hist, A, direct=direct)


def scan_terms(mamba, inputs, source, hist, A, *, direct=None):
    """Run with an explicit positive time step and a separate recurrent input."""
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    u, _, b, c, z = inputs
    y = selective_scan_fn(source, hist.to(u.dtype), A, b, c, delta_softplus=False)
    skip = u if direct is None else direct
    y = (y.float() + mamba.D.float()[None, :, None] * skip) * F.silu(z.float())
    return mamba.out_proj(y.transpose(1, 2).to(u.dtype))


@torch.no_grad()
def trace_states(mamba, inputs, r, write_only=False):
    """Explicit FP32 h_t for small diagnostic subsets, before C, D, z or projection."""
    hist, write, A = recurrent_terms(mamba, inputs, r, write_only)
    h = hist.new_zeros(hist.shape[0], *A.shape)
    states = []
    for t in range(hist.size(-1)):
        h = (hist[:, :, t, None] * A).exp() * h + (
            (write[:, :, t] * inputs.current[:, :, t].float())[:, :, None]
            * inputs.write[:, None, :, t].float())
        states.append(h)
    return torch.stack(states, 1)


class JointBlock(nn.Module):
    def __init__(self, cin, cout, graph):
        super().__init__()
        from mamba_ssm import Mamba
        self.spatial = unit_gcn(cin, cout, graph)
        self.norm = nn.LayerNorm(cout)
        self.mamba = Mamba(d_model=cout, d_state=16, d_conv=4, expand=1, use_fast_path=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x, weight, write_only, trace, *, source_mask=None):
        x = self.spatial(x, source_mask=source_mask)
        n, c, t, v = x.shape
        tokens = x.permute(0, 3, 2, 1).reshape(n * v, t, c)
        inputs = prepare_scan(self.mamba, self.norm(tokens))
        if trace is not None:
            trace.append(trace_states(self.mamba, inputs, weight, write_only))
        result = joint_scan(self.mamba, inputs, weight, write_only)
        return F.silu(self.bn((tokens + result).view(n, v, t, c).permute(0, 3, 2, 1).contiguous()))


class Model(nn.Module):
    """Same initialized network in both arms. Standard bypasses STCE completely."""
    def __init__(self, num_class=60):
        super().__init__()
        graph = Graph().A
        self.input_bn = nn.BatchNorm1d(2 * 25 * 3)
        self.blocks = nn.ModuleList(JointBlock(cin, cout, graph) for cin, cout in
                                    ((3, 64), (64, 96), (96, 160)))
        self.fc = nn.Linear(160, num_class)
        self.consistency = Consistency()

    def forward(self, x, mode='standard', trace=None):
        if mode not in ('standard', 'bone', 'motion', 'fixed', 'input', 'write', 'full'):
            raise ValueError(mode)
        n, _, t, v, m = x.shape
        p = x.permute(0, 4, 2, 3, 1).contiguous()
        r = None
        if mode != 'standard':
            with torch.autocast(x.device.type, enabled=False):
                weight = self.consistency(p.float(), mode)
            if mode == 'input':
                p = p * weight[..., None]
            else:
                r = weight.transpose(2, 3).reshape(n * m * v, 1, t)
        y = self.input_bn(p.permute(0, 1, 3, 4, 2).reshape(n, -1, t))
        y = y.view(n * m, v, 3, t).permute(0, 2, 3, 1).contiguous()
        for i, layer in enumerate(self.blocks):
            if i:
                y = F.avg_pool2d(y, (2, 1))
                if r is not None:
                    r = F.avg_pool1d(r, 2)
            y = layer(y, r, mode == 'write', trace if i == 0 else None)
        return self.fc(y.mean((2, 3)).reshape(n, m, -1).mean(1))
