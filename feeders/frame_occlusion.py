"""Fixed-length bursts on the NTU frame grid before 64-frame resampling."""

import numpy as np
from torch.utils.data import Dataset

from feeders.tools import valid_crop_resize


WINDOW_SIZE = 64
FRAME_COUNTS = (0, 10, 20, 30, 40, 50)
MASK_SEEDS = (2026, 2027, 2028)


def effective_lengths(feeder):
    lengths = np.empty(len(feeder), dtype=np.int64)
    for index in range(len(feeder)):
        observed = np.flatnonzero(np.any(feeder.raw_sample(index) != 0, axis=(0, 2, 3)))
        if not observed.size:
            raise ValueError(f'Empty skeleton sequence: {feeder.sample_name[index]}')
        lengths[index] = observed[-1] + 1
    return lengths


def make_windows(lengths, count, seed):
    prefix = np.minimum(lengths, 100)
    width = np.minimum(prefix, count)
    if count == 0:
        return np.zeros_like(lengths), width
    start = np.random.default_rng(seed).integers(0, prefix - width + 1)
    return start, width


def mask_and_resize(raw, length, start, width):
    data = raw[:, :length].copy()
    data[:, start:start + width] = 0
    data = valid_crop_resize(data, length, [1.0], WINDOW_SIZE)
    # Closest source bin at each output-frame center, matching the resize grid.
    source = ((2 * np.arange(WINDOW_SIZE) + 1) * length) // (2 * WINDOW_SIZE)
    missing = (start <= source) & (source < start + width)
    data[:, missing] = 0  # Linear interpolation can otherwise add nonzero boundary values.
    return data, missing


class FrameOcclusion(Dataset):
    def __init__(self, feeder, lengths, starts, widths, include_clean=False):
        self.feeder, self.lengths, self.starts, self.widths = feeder, lengths, starts, widths
        self.include_clean = include_clean

    def __len__(self):
        return len(self.feeder)

    def __getitem__(self, index):
        raw = self.feeder.raw_sample(index)
        length = self.lengths[index]
        data, missing = mask_and_resize(raw, length, self.starts[index], self.widths[index])
        if self.include_clean:
            clean, _ = mask_and_resize(raw, length, 0, 0)
        else:
            clean = np.empty(0, dtype=np.float32)
        return data, self.feeder.label[index], missing, clean
