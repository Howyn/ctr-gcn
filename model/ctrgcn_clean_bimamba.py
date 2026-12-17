"""Clean-trained part scans and observation-weighted aggregation at inference."""

import torch
from torch.nn import functional as F

from model.ctrgcn import Model as CTRGCN
from model.ctrgcn_reliable_bimamba import PartRepair


def temporal_weights(confidence):
    """Map N,M,T,3 directional support to normalized weights for each CTR-GC scale."""
    r = confidence[..., :2].amax(-1) * confidence[..., 2]
    r = r.flatten(0, 1).float().unsqueeze(1)
    # Penalize isolated observations and weakly supported gap boundaries. Never
    # assign mass to unavailable frames just because their neighbours are valid.
    local = sum(F.avg_pool1d(r, k, stride=1, padding=k // 2, count_include_pad=False)
                for k in (3, 5, 9)) / 3
    support = r * local
    weights = {}
    for stride in (1, 2, 4):
        w = F.avg_pool1d(support, stride)
        mass = w.sum(-1, keepdim=True)
        # No evidence for a person: retain the original uniform reduction.
        w = torch.where(mass > 0, w / mass.clamp_min(1e-12), 1. / w.size(-1))
        weights[w.size(-1)] = w.unsqueeze(-1)
    return weights


class Model(CTRGCN):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        with torch.random.fork_rng(devices=[]):
            self.repair = PartRepair(learn_missing=False)

    def encode(self, x, confidence=None, topology=None):
        if confidence is None:
            confidence = x.new_ones(x.size(0), x.size(-1), x.size(2), 3)
        return self.forward_features(x, refine=lambda h: self.repair(h, confidence), topology=topology)

    def forward(self, x):
        # This is the only training path. It takes neither masks nor teacher outputs.
        return self.classify_features(self.encode(x))


def weighted_head(model, features, weights):
    n, m, c, time, _ = features.shape
    w = weights[time].view(n, m, 1, time)
    pooled = (features.float().mean(-1) * w).sum(-1).mean(1)
    return model.fc(model.drop_out(pooled.to(features.dtype)))


def baseline_with_aux(model, x, weights):
    """Same auxiliary operation on frozen original CTR-GCN and parallel Mamba."""
    final, early = model.forward_features(x, return_early=True, topology=weights)
    logits = weighted_head(model, final, weights)
    if hasattr(model, 'temporal_branch'):
        tokens = early.mean(-1).transpose(1, 2).contiguous()
        reliability = weights[tokens.size(1)][:, 0, :, 0]
        delta = model.temporal_branch(tokens, final.size(1), reliability)
        logits = logits.float() + F.linear(delta, model.fc.weight).float()
    return logits


def ablations(model, x, confidence):
    """Compute the two pooling ablations without repeating the spatial backbone."""
    if confidence is None:
        clean = model(x)
        return dict.fromkeys(('ungated', 'main', 'main_pool', 'main_graph', 'full'), clean)
    weights = temporal_weights(confidence)
    plain = model.encode(x, confidence)
    graph = model.encode(x, confidence, weights)
    return dict(ungated=model(x), main=model.classify_features(plain),
                main_pool=weighted_head(model, plain, weights),
                main_graph=model.classify_features(graph), full=weighted_head(model, graph, weights))
