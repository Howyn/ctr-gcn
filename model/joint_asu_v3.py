"""Joint features plus bounded, channel-adaptive Mamba write residuals."""

import torch
from torch import nn

from model import joint_asu_v2 as v2
from model.joint_asu import joint_scan, trace_states


class WriteResidual(nn.Module):
    """Learn how much local detail to retain in the recurrent write only."""

    def __init__(self, channels):
        super().__init__()
        # Constant init leaves the initial backbone, RNG and sampler unchanged.
        self.bias = nn.Parameter(torch.full((1, channels, 1), .1))
        self.confidence_scale = nn.Parameter(torch.zeros_like(self.bias))
        self.detail_scale = nn.Parameter(torch.zeros_like(self.bias))

    def forward(self, u, r, active, mode):
        x = u.float()
        delta = v2.correct(x, r, active, 3) - x
        # A positive gain attenuates temporal detail. Negative gains let a
        # channel restore detail after the first feature correction.
        relative = delta.abs() / (x.abs() + delta.abs() + 1e-4)
        gain = .5 * torch.tanh(self.bias + self.confidence_scale * (1-r)
                               + self.detail_scale * relative)
        if mode == 'shrink':
            gain = gain.clamp_min(0)
        elif mode == 'detail':
            gain = gain.clamp_max(0)
        elif mode == 'constant':
            gain = .5 * self.bias.tanh()
        return (x + gain * delta).to(u.dtype)


class Model(v2.Model):
    def __init__(self):
        super().__init__()
        self.write_residuals = nn.ModuleList(
            WriteResidual(layer.mamba.D.numel()) for layer in self.blocks)

    def forward(self, x, mode='full', trace=None):
        if mode in ('shrink', 'detail', 'constant'):
            return super().forward(x, 'full', trace, gain=mode)
        if mode not in ('full', 'features', 'scan', 'standard'):
            raise ValueError(mode)
        return super().forward(x, mode, trace, gain='adaptive')

    def scan_block(self, index, raw, r, active, mode, trace, gain):
        mamba = self.blocks[index].mamba
        mapped = v2.scan_confidence(mamba, r, active)
        current = self.write_residuals[index](raw.current, mapped, active, gain)
        # Exactly the original delta, B, C, D*u, and z for this block.
        fields = raw._replace(current=current)
        if trace is not None:
            trace.append(trace_states(mamba, fields, None))
        return joint_scan(mamba, fields, None, direct=raw.current)
