"""Add bidirectional Mamba feature corrections at interpolated gaps."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class BidirectionalGapRepair(nn.Module):
    def __init__(self, branch, *, use_reverse=True):
        super().__init__()
        self.use_reverse = use_reverse
        self.norm = deepcopy(branch.norm)
        self.mamba = deepcopy(branch.mamba)
        channels = branch.project.in_features
        self.project = nn.Linear(2 * channels, channels, bias=False, device=branch.project.weight.device)
        nn.init.zeros_(self.project.weight)
        self.requires_grad_(True)

    def forward(self, tokens, features, gap_weight):
        normalized = self.norm(tokens)
        forward = self.mamba(normalized)
        # The forward control uses the current token in the second projection slot.
        context = self.mamba(normalized.flip(1)).flip(1) if self.use_reverse else normalized
        delta = self.project(torch.cat((forward, context), dim=-1))
        return features + delta * gap_weight[..., None].to(delta.dtype)


def branch_inputs(model, data):
    """Expose the ordinary parallel branch inputs without changing its classifier path."""
    final, early = model.forward_features(data, return_early=True)
    tokens = early.mean(dim=-1).transpose(1, 2).contiguous()
    branch = model.temporal_branch
    features = branch.mamba(branch.norm(tokens))
    return model.classify_features(final).float(), tokens, features


def classify_branch(model, backbone_logits, features, people):
    correction = model.temporal_branch.readout(features, people)
    return backbone_logits + F.linear(correction, model.fc.weight).float()


def token_fraction(mask, tokens):
    return mask.reshape(tokens.shape[0], tokens.shape[1], 2).float().mean(dim=-1)
