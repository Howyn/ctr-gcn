"""Training-only class-guided body-part suppression for the fixed graph scan."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from model.joint_visible import Model

# NTU one-based numbering. Unlike the evaluation masks these form a partition.
GROUPS = dict(left_arm=[5, 6, 7, 8, 22, 23], right_arm=[9, 10, 11, 12, 24, 25],
              left_leg=[13, 14, 15, 16], right_leg=[17, 18, 19, 20],
              trunk_head=[1, 2, 3, 4, 21])
AUX_WEIGHT = 0.3


@contextmanager
def batch_stats_only(model):
    """Keep training normalization/gradients, update running statistics just once."""
    layers = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
              and m.training and m.track_running_stats]
    try:
        for m in layers:
            m.track_running_stats = False
        yield
    finally:
        for m in layers:
            m.track_running_stats = True


@torch.no_grad()
def choose_part(features, class_weights, visible, groups):
    """Return one group per clip (-1 to skip); average people, not empty slots."""
    n = len(class_weights)
    with torch.autocast(features.device.type, enabled=False):
        # (clip, actor, channel, time, joint), CAM rectified before averaging.
        y = features.unflatten(0, (n, -1)).float()
        cam = (y * class_weights.float()[:, None, :, None, None]).sum(2).relu().mean(2)
        valid = visible.view(n, -1, 1, 25) & groups[None, None, :, :]
        counts = valid.sum(-1)
        person_scores = (cam[:, :, None, :] * valid).sum(-1) / counts.clamp_min(1)
        people = (counts > 0).sum(1)
        scores = person_scores.sum(1) / people.clamp_min(1)
        best, choice = scores.max(1)
        eligible = ((people > 0).sum(1) >= 2) & (best > 0)
        return choice.masked_fill(~eligible, -1)


class Complement(Model):
    def __init__(self, num_class=60):
        super().__init__(num_class)
        self.register_buffer('groups', torch.tensor([[j in ids for j in range(1, 26)]
                                                    for ids in GROUPS.values()]), persistent=False)

    def forward(self, x, mode='complement'):
        if mode != 'complement':
            raise ValueError(mode)
        return super().forward(x, 'fixed')

    def training_losses(self, x, labels):
        if not self.training:
            raise RuntimeError('Part selection is training-only.')
        people = x.size(-1)
        encoded, seen = self.encode(x)
        logits, features = self.finish(encoded, seen, people)
        main = F.cross_entropy(logits, labels)
        choice = choose_part(features, self.fc.weight.detach()[labels], seen, self.groups)
        ids = torch.where(choice >= 0)[0]
        if not ids.numel():
            return logits, main, main.new_zeros(()), choice
        # Same body part for both people. Select whole clips before auxiliary BN.
        keep = seen.view(len(x), people, 25)[ids] & ~self.groups[choice[ids], None, :]
        selected = encoded.unflatten(0, (len(x), people))[ids].flatten(0, 1)
        with batch_stats_only(self):
            aux, _ = self.finish(selected, keep.flatten(0, 1), people)
        return logits, main, F.cross_entropy(aux, labels[ids]), choice
