"""All-copy Frame300 windows with directional evidence for the part scan."""

import numpy as np
from torch.utils.data import Dataset

from feeders.feeder_ntu_frame300 import (
    ALIGNED_FRAMES, FRAME_COUNTS, OCCLUSION_PREFIX, _frame_features,
)


def training_probabilities(epoch):
    if not 1 <= epoch <= 30:
        raise ValueError('Expected a one-based epoch in [1, 30].')
    if epoch <= 12:
        return (1., 0., 0., 0., 0., 0.)
    if epoch <= 18:
        return (.50, .10, .10, .10, .10, .10)
    if epoch <= 24:
        return (.35, .08, .10, .14, .16, .17)
    return (.30, .05, .10, .15, .20, .20)


def inputs(raw, start, count, *, interpolate=True, original_window=False):
    distances = np.zeros((ALIGNED_FRAMES, raw.shape[3]), dtype=np.float32)
    data, _, observed, source = _frame_features(
        raw, start, count, mask_all_copies=True, interpolate=interpolate, distances=distances,
        return_source=True, original_window=original_window)
    length = int(source.max()) + 1
    visible = observed[:, :length]
    # Boundary evidence is computed on a single copy, before replicating it.
    # E.g. an initial gap cannot borrow the end of a previous repetition.
    t = np.arange(length)
    left = np.maximum.accumulate(np.where(visible, t, -1), axis=1)
    right = np.minimum.accumulate(np.where(visible, t, length)[:, ::-1], axis=1)[:, ::-1]
    confidence = np.empty((visible.shape[0], length, 3), dtype=np.float32)
    confidence[..., 0] = (left >= 0) / (1 + (t - left) / 6.)
    confidence[..., 1] = (right < length) / (1 + (right - t) / 6.)
    confidence[..., 2] = visible | (distances[:length].T > 0)
    unique = observed & (np.arange(ALIGNED_FRAMES) < length)
    return data, unique, confidence[:, source]


class Windows(Dataset):
    def __init__(self, feeder, counts, starts):
        self.feeder = feeder
        self.counts = np.broadcast_to(counts, (len(feeder),))
        self.starts = np.broadcast_to(starts, (len(feeder),))

    @classmethod
    def training(cls, feeder, seed, epoch):
        if feeder.split != 'train':
            raise ValueError('Only the training split is allowed for fitting.')
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        counts = rng.choice(FRAME_COUNTS, size=len(feeder), p=training_probabilities(epoch))
        return cls(feeder, counts, rng.integers(0, OCCLUSION_PREFIX - counts + 1))

    def __len__(self):
        return len(self.feeder)

    def __getitem__(self, index):
        values = inputs(self.feeder.raw_sample(index), int(self.starts[index]), int(self.counts[index]))
        return (*values, int(self.feeder.label[index]), index)
