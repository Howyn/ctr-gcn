"""CTR-GCN with an early parallel Mamba correction, trained end to end."""

import torch
from torch.nn import functional as F

from model.ctrgcn import Model as CTRGCN
from model.ctrgcn_mamba_probe import EarlyMambaBranch


class Model(CTRGCN):
    def __init__(self, use_reliability=False, **kwargs):
        super().__init__(**kwargs)
        self.use_reliability = use_reliability
        # Constructing a branch must not shift the training sampler's RNG.
        with torch.random.fork_rng(devices=[]):
            self.temporal_branch = EarlyMambaBranch(self)

    def forward(self, x):
        final, early = self.forward_features(x, return_early=True)
        people = final.shape[1]
        tokens = early.mean(dim=-1).transpose(1, 2).contiguous()
        reliability = None
        if self.use_reliability:
            # Position XYZ only, so unobserved actors and synthetic gaps have zero support.
            observed = x[:, :3].ne(0).any(dim=(1, 3)).transpose(1, 2)
            observed = observed.reshape(tokens.shape[0], 1, -1).float()
            reliability = F.avg_pool1d(observed, 2, stride=2, ceil_mode=True).squeeze(1)
        correction = self.temporal_branch(tokens, people, reliability)
        return self.classify_features(final).float() + F.linear(correction, self.fc.weight).float()
