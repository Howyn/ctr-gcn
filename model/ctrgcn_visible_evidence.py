"""A small temporal classifier on observed poses and genuine adjacent motion."""

import torch
from torch import nn
from torch.nn import functional as F


class VisibleEvidence(nn.Module):
    def __init__(self, joints, classes, channels=96):
        super().__init__()
        self.input_conv = nn.Conv1d(6 * joints, channels, 3, padding=1, bias=False)
        self.temporal_conv = nn.Conv1d(channels, channels, 3, padding=1, bias=False)
        self.classifier = nn.Linear(channels, classes, bias=False)
        nn.init.zeros_(self.classifier.weight)

    def forward(self, data, observed):
        batch, people, _ = observed.shape
        # N,M,3,V,T. The observation mask excludes interpolated frames and repeated copies.
        positions = data[:, :3].permute(0, 4, 1, 3, 2).flatten(2, 3)
        positions = positions * observed[:, :, None, :]
        adjacent = observed[..., 1:] & observed[..., :-1]
        motion = positions.diff(dim=-1) * adjacent[:, :, None, :]
        motion = F.pad(motion, (0, 1))
        inputs = torch.cat((positions, motion), dim=2).flatten(0, 1)
        valid = observed.reshape(batch * people, 1, -1)
        support = F.avg_pool1d(valid.float(), 3, stride=1, padding=1).clamp_min(1 / 3)
        features = F.gelu(self.input_conv(inputs) / support) * valid
        features = F.gelu(self.temporal_conv(features) / support) * valid
        summed = features.reshape(batch, people, features.shape[1], -1).sum(dim=(1, 3))
        pooled = summed / observed.sum(dim=(1, 2)).clamp_min(1)[:, None]
        return self.classifier(pooled)
