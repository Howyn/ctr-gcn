"""A residual classifier for visible skeleton fragments with unresolved gaps."""

import torch
from torch import nn
from torch.nn import functional as F

from graph.ntu_rgb_d import inward, num_node


class MultiscaleEvidence(nn.Module):
    kernels = (3, 5, 9)

    def __init__(self, classes, width=64, *, mix_channels=None):
        super().__init__()
        parents = torch.arange(num_node)
        for joint, parent in inward:
            parents[joint] = parent
        self.register_buffer('parents', parents)
        self.filters = nn.ModuleList(nn.Conv1d(9 * num_node, width, k, padding=k // 2, bias=False)
                                     for k in self.kernels)
        inputs = width * len(self.kernels)
        channels = inputs if mix_channels is None else mix_channels
        self.mix = nn.Sequential(nn.Linear(inputs, channels, bias=False),
                                 nn.LayerNorm(channels), nn.GELU())
        self.classifier = nn.Linear(2 * channels, classes, bias=False)
        nn.init.zeros_(self.classifier.weight)

    def forward(self, data, observed):
        # Only original, genuinely visible frames contribute, once per person.
        batch, people, length = observed.shape
        valid = observed.reshape(batch * people, 1, length)
        xyz = data[:, :3].permute(0, 4, 1, 3, 2).flatten(0, 1)
        xyz = xyz.masked_fill(~valid[:, :, None], 0)
        bones = xyz - xyz.index_select(2, self.parents)
        adjacent = valid[..., 1:] & valid[..., :-1]
        velocity = F.pad(xyz.diff(dim=-1) * adjacent[:, :, None], (0, 1))
        inputs = torch.cat((xyz, bones, 10 * velocity), dim=1).flatten(1, 2)
        outputs = []
        for k, conv in zip(self.kernels, self.filters):
            support = F.avg_pool1d(valid.float(), k, stride=1, padding=k // 2).clamp_min(1 / k)
            outputs.append(F.gelu(conv(inputs).float() / support))
        tokens = self.mix(torch.cat(outputs, dim=1).transpose(1, 2)).float().reshape(batch, people * length, -1)
        keep = observed.reshape(batch, -1, 1)
        average = (tokens * keep).sum(1) / keep.sum(1).clamp_min(1)
        peak = tokens.masked_fill(~keep, -torch.inf).amax(1)
        peak = torch.where(keep.any(1), peak, 0.)
        return self.classifier(torch.cat((average, peak), dim=1))


class SingleScaleEvidence(MultiscaleEvidence):
    """Matched residual control. Keep the same 192-D readout and pooling."""
    kernels = (5,)

    def __init__(self, classes):
        # Nearest integer to (225*64*(3+5+9) + 192**2) / (225*5 + 192).
        super().__init__(classes, width=214, mix_channels=192)
