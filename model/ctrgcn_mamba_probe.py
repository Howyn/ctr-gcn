"""A zero-initialized Mamba correction on a frozen CTR-GCN."""

import torch
from torch import nn
from torch.nn import functional as F


class EarlyMambaBranch(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        from mamba_ssm import Mamba

        # l7 precedes the second temporal downsampling in l8.
        channels = backbone.l7.gcn1.bn.num_features
        self.norm = nn.LayerNorm(channels)
        self.mamba = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2, use_fast_path=True)
        self.project = nn.Linear(channels, backbone.fc.in_features, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, tokens, people):
        features = self.mamba(self.norm(tokens))
        pooled = features.unflatten(0, (-1, people)).mean(dim=2).mean(dim=1)
        return self.project(pooled)


def paired_logits(backbone, branch, data):
    def capture(_module, _inputs, output):
        # One sequence per person. The frozen backbone remains in evaluation mode.
        captured.append(output.mean(dim=-1).transpose(1, 2).contiguous())

    captured = []
    with torch.no_grad(), backbone.l7.register_forward_hook(capture):
        baseline = backbone(data)
    tokens, = captured
    correction = branch(tokens, data.shape[-1])
    # Apply the same frozen classifier weights to the additive feature correction.
    adjusted = baseline.float() + F.linear(correction, backbone.fc.weight).float()
    return baseline, adjusted
