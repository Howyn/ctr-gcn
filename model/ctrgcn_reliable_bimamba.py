"""Part-wise bidirectional state correction inside CTR-GCN and one visible feature readout."""

import torch
from torch import nn
from torch.nn import functional as F

from model.ctrgcn import Model as CTRGCN
from model.ctrgcn_multiscale_evidence import MultiscaleEvidence
from model.mamba_frame_state import prepare_scan, scan


# NTU joint numbers, one partition without duplicated shoulders or hip joints.
PARTS = ((5, 6, 7, 8, 22, 23), (9, 10, 11, 12, 24, 25),
         (13, 14, 15, 16), (17, 18, 19, 20), (1, 2, 3, 4, 21))


class PartRepair(nn.Module):
    def __init__(self, channels=128, width=64, *, learn_missing=True):
        super().__init__()
        from mamba_ssm import Mamba

        assignment = torch.zeros(25, len(PARTS))
        for i, joints in enumerate(PARTS):
            assignment[torch.tensor(joints) - 1, i] = 1.
        self.register_buffer('pool', assignment / assignment.sum(0))
        self.register_buffer('part', assignment.argmax(dim=1))
        self.embed = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.missing = nn.Parameter(torch.randn(width) * .02) if learn_missing else None
        self.mamba = Mamba(d_model=width, d_state=16, d_conv=4, expand=1)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels, bias=False))
        nn.init.zeros_(self.project[-1].weight)

    def forward(self, features, confidence):
        # confidence: N,M,300,3. Channels are forward/backward support and
        # availability (observed or interpolated). Zero availability blocks SSM writes.
        nm, channels, length, _ = features.shape
        conf = confidence.reshape(nm, length, 2, 3)
        support = conf[..., :2].mean(2)
        writes = (conf[..., :2] * conf[..., 2:]).mean(2)
        tokens = (features @ self.pool).permute(0, 3, 2, 1)
        tokens = self.embed(tokens)
        if self.missing is not None:
            tokens = tokens + (1 - writes.amax(-1))[:, None, :, None] * self.missing
        tokens = tokens.flatten(0, 1)
        fw, bw = writes.repeat_interleave(len(PARTS), 0).unbind(-1)
        # Both scans use identical parameters. Only the input-dependent B term
        # is rescaled, preserving the native state transition and direct path.
        with torch.autocast(device_type=features.device.type, enabled=False):
            sequence = torch.cat((tokens, tokens.flip(1)), dim=0).float().contiguous()
            weight = torch.cat((fw, bw.flip(1)), dim=0)
            result = scan(self.mamba, prepare_scan(self.mamba, sequence), None,
                          'standard', write_weight=weight)
        left, right = result.chunk(2, dim=0)
        direction = support / support.sum(-1, keepdim=True).clamp_min(1e-6)
        a, b = direction.repeat_interleave(len(PARTS), 0).unbind(-1)
        combined = left * a[..., None] + right.flip(1) * b[..., None]
        delta = self.project(combined).reshape(nm, len(PARTS), length, channels)
        # The convolution backbone retains its original per-joint residual.
        return features + delta.permute(0, 3, 2, 1).index_select(3, self.part)


class Model(CTRGCN):
    def __init__(self, variant='full', **kwargs):
        super().__init__(**kwargs)
        if variant not in ('full', 'main', 'aux', 'backbone'):
            raise ValueError(variant)
        self.repair = PartRepair() if variant in ('full', 'main') else None
        self.visible = None
        if variant in ('full', 'aux'):
            # Reuse the multiscale extractor, replacing the old standalone
            # classifier with a projection to the backbone feature space.
            self.visible = MultiscaleEvidence(self.fc.in_features)
            projection = self.visible.classifier
            self.visible.classifier = nn.Sequential(nn.LayerNorm(projection.in_features), projection)

    def pooled_features(self, data, confidence):
        refine = None if self.repair is None or confidence is None else lambda x: self.repair(x, confidence)
        features = self.forward_features(data, refine=refine)
        return features.mean(dim=(3, 4)).mean(dim=1)

    @staticmethod
    def visible_weight(observed, confidence):
        # Only people with real observations contribute to the support estimate.
        people = observed.any(-1)
        trust = (confidence[..., :2].amax(-1) * confidence[..., 2]).mean(-1)
        deficit = ((1 - trust) * people).sum(1) / people.sum(1).clamp_min(1)
        return .15 + .85 * (2 * deficit).clamp(0, 1)

    def forward(self, data, observed, confidence):
        pooled = self.pooled_features(data, confidence)
        if self.visible is not None:
            weight = self.visible_weight(observed, confidence)
            pooled = pooled + weight[:, None] * self.visible(data, observed)
        return self.fc(self.drop_out(pooled))
