"""CTR-GCN and Mamba with reliability-guided temporal evidence readout."""

import torch
import torch.nn as nn
from torch.nn import functional as F

from model.ctrgcn_mamba import Model as CTRGCNMamba


class SegmentReadout(nn.Module):
    """Learn segment relevance separately from its observed frame support."""

    def __init__(self, channels, segment_length=5):
        super().__init__()
        self.segment_length = segment_length
        self.score = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 32),
                                   nn.GELU(), nn.Linear(32, 1, bias=False))
        nn.init.zeros_(self.score[-1].weight)

    def forward(self, tokens, reliability):
        original = tokens.float()
        weight = reliability.float()
        padding = (-tokens.shape[1]) % self.segment_length
        weight = F.pad(weight, (0, padding)).unflatten(1, (-1, self.segment_length))
        segments = F.pad(original, (0, 0, 0, padding)).unflatten(1, (-1, self.segment_length))
        support = weight.sum(dim=2)
        denominator = support.masked_fill(support == 0, 1)
        evidence = (weight[..., None] * segments).sum(dim=2) / denominator[..., None]
        scores = self.score(evidence).squeeze(-1).float()
        # A finite softmax fallback also keeps the all-missing backward pass finite.
        has_observation = support.sum(dim=1, keepdim=True) > 0
        scores = scores + support.clamp_min(0.25).log()
        scores = scores.masked_fill((support == 0) & has_observation, -torch.inf)
        pooled = (scores.softmax(dim=1)[..., None] * evidence).sum(dim=1)
        return torch.where(has_observation, pooled, original.mean(dim=1))


class VisibleLocalMotion(nn.Module):
    """Refine observed tokens with ordered, reliability-weighted adjacent changes."""

    def __init__(self, channels):
        super().__init__()
        self.project = nn.Linear(2 * channels, channels, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, tokens, reliability):
        # Padding repeats the boundary value with zero neighbor support.
        previous = torch.cat((tokens[:, :1], tokens[:, :-1]), dim=1)
        following = torch.cat((tokens[:, 1:], tokens[:, -1:]), dim=1)
        previous_weight = F.pad(reliability[:, :-1], (1, 0))
        following_weight = F.pad(reliability[:, 1:], (0, 1))
        differences = torch.cat(((tokens - previous) * previous_weight[..., None],
                                  (following - tokens) * following_weight[..., None]), dim=-1)
        support = (previous_weight + following_weight).clamp_min(1)
        local = self.project(differences / support[..., None])
        return local * reliability[..., None]


class Model(CTRGCNMamba):
    def __init__(self, use_reliability=True, use_local_motion=False, **kwargs):
        super().__init__(**kwargs)
        if use_local_motion and not use_reliability:
            raise ValueError('Local motion requires the observed reliability weights.')
        self.use_reliability = use_reliability
        channels = self.fc.in_features
        with torch.random.fork_rng(devices=[]):
            self.segment_readout = SegmentReadout(channels)
            self.local_motion = VisibleLocalMotion(channels) if use_local_motion else None

    def forward(self, x, *, observed=None):
        tokens, people = self.temporal_tokens(x)
        temporal = tokens + self.temporal_mamba(self.temporal_norm(tokens))
        reliability = tokens.new_ones(tokens.shape[:2], dtype=torch.float32)
        if self.use_reliability:
            if observed is None:
                observed = x[:, :3].ne(0).any(dim=(1, 3)).transpose(1, 2)
            reliability = observed.reshape(tokens.shape[0], tokens.shape[1], 4).float().mean(dim=-1)
        if self.local_motion is not None:
            temporal = temporal + self.local_motion(tokens, reliability)
        pooled = self.segment_readout(temporal, reliability).unflatten(0, (-1, people)).mean(dim=1)
        return self.fc(self.drop_out(pooled))
