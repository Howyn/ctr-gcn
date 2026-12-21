"""Budget-matched temporal convolution controls for the frozen frame300 backbone."""
import math

from torch import nn
from torch.nn import functional as F


class TemporalAdapter(nn.Module):
    """Ordinary local residual in the same token slots as the gap repair."""

    def __init__(self, channels, budget):
        super().__init__()
        width = max(1, math.ceil((budget - 2 * channels) / (4 * channels)))
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(channels, width, 3, padding=1, bias=False)
        self.project = nn.Linear(width, channels, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, tokens, features, gap_weight):
        hidden = self.conv(self.norm(tokens).transpose(1, 2))
        delta = self.project(F.gelu(hidden.transpose(1, 2)))
        return features + delta * gap_weight[..., None].to(delta.dtype)


class PositionHead(nn.Module):
    """Plain temporal CNN on the same observed XYZ, no motion or support normalization."""

    def __init__(self, joints, classes, budget):
        super().__init__()
        width = 1
        while width * (9 * joints + 3 * width + classes) < budget:
            width += 1
        self.conv1 = nn.Conv1d(3 * joints, width, 3, padding=1, bias=False)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1, bias=False)
        self.classifier = nn.Linear(width, classes, bias=False)
        nn.init.zeros_(self.classifier.weight)

    def forward(self, data, observed):
        batch, people, _ = observed.shape
        xyz = data[:, :3].permute(0, 4, 1, 3, 2).reshape(batch * people, -1, data.size(2))
        valid = observed.flatten(0, 1)[:, None, :]
        x = F.gelu(self.conv1(xyz * valid)) * valid
        x = F.gelu(self.conv2(x)) * valid
        pooled = x.view(batch, people, x.size(1), -1).sum(dim=(1, 3))
        return self.classifier(pooled / observed.sum(dim=(1, 2)).clamp_min(1)[:, None])
