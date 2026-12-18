"""Offline, multi-lag motion conditioning inside each joint's Mamba-1 scan."""

import torch
from torch import nn
from torch.nn import functional as F

from model.joint_asu import joint_scan, trace_states
from model.joint_asu_v2 import Model as FeatureModel
from model.mamba_frame_state import project_scan


class MotionSelection(nn.Module):
    """Learn signed past/future contrasts and mix channels before selection."""
    def __init__(self, channels):
        super().__init__()
        # Initialize as a centered difference. Learned taps remain zero-DC
        # because every neighbour is compared to the current observation.
        self.left = nn.Parameter(torch.full((1, channels, 1), -.5))
        self.right = nn.Parameter(torch.full((1, channels, 1), .5))
        self.mix = nn.Linear(channels, channels, bias=False)

    def contrasts(self, u, single=False):
        offsets = (1, 1, 1) if single else (1, 2, 4)
        chunks = []
        for lag, x, a, b in zip(offsets, u.chunk(3, 1), self.left.chunk(3, 1),
                                self.right.chunk(3, 1)):
            # Clamp time at both ends; no circular wrap or cross-joint roll.
            past = torch.cat((x[..., :1].expand(-1, -1, lag), x[..., :-lag]), -1)
            future = torch.cat((x[..., lag:], x[..., -1:].expand(-1, -1, lag)), -1)
            chunks.append(a * (past - x) + b * (future - x))
        return torch.cat(chunks, 1)

    def forward(self, raw, single=False):
        # Normalize across channels, not time. The residual can have either sign.
        u = raw.current
        x = F.layer_norm(u.float().transpose(1, 2), (u.size(1),)).transpose(1, 2)
        motion = self.mix(self.contrasts(x, single).transpose(1, 2)).transpose(1, 2)
        return (u + motion).to(u.dtype).contiguous()


class Model(FeatureModel):
    def __init__(self, num_class=60):
        super().__init__(num_class)
        self.motion = nn.ModuleList(MotionSelection(b.mamba.D.numel()) for b in self.blocks)

    def forward(self, x, mode='full', trace=None):
        if mode in ('standard', 'features'):
            return super().forward(x, mode, trace)
        if mode not in ('single', 'full', 'scan', 'selection_only', 'write_only'):
            raise ValueError(mode)
        # Delegate identical STCE, pooling, normalization and XYZ processing to V2.
        return super().forward(x, 'scan' if mode == 'scan' else 'full', trace, gain=mode)

    def scan_block(self, index, raw, r, active, mode, trace, gain):
        mamba = self.blocks[index].mamba
        value = self.motion[index](raw, single=gain == 'single')
        if gain == 'write_only':
            fields = raw._replace(current=value)
        else:
            fields = project_scan(mamba, value, raw.gate)
            if gain == 'selection_only':
                fields = fields._replace(current=raw.current)
        if trace is not None:
            trace.append(trace_states(mamba, fields, None))
        # The original skip D*u, output gate z and outer residual are unchanged.
        return joint_scan(mamba, fields, None, direct=raw.current)


class MotionOnly(Model):
    """Independently train the single-lag scan with no feature correction."""
    def __init__(self, num_class=60):
        super().__init__(num_class)
        self.consistency.requires_grad_(False)

    def forward(self, x, mode='motion_only', trace=None):
        if mode != 'motion_only':
            raise ValueError(mode)
        # The parent 'scan' route skips correction. The gain argument selects
        # the V4 lag pattern independently of that route.
        return FeatureModel.forward(self, x, 'scan', trace, gain='single')
