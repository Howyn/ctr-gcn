"""NTU60 input for clean training and fixed-length consecutive-frame tests."""

import numpy as np
from torch.utils.data import Dataset

from feeders.feeder_ntu import Feeder as JointFeeder
from feeders.tools import random_rot


ALIGNED_FRAMES = 300
OCCLUSION_PREFIX = 100
FRAME_COUNTS = (0, 10, 20, 30, 40, 50)
MASK_SEEDS = (2026, 2027, 2028)
REFERENCE_JOINT = 1  # NTU joint 2, using zero-based indexing.


def window_starts(samples, count, seed):
    if count not in FRAME_COUNTS:
        raise ValueError(f'Unsupported frame occlusion length: {count}')
    if count == 0:
        return np.zeros(samples, dtype=np.int64)
    return np.random.default_rng(seed).integers(0, OCCLUSION_PREFIX - count + 1, size=samples)


def frame_features(raw, start=0, count=0, *, mask_all_copies=False):
    """Repeat XYZ to 300 frames, mask a window, then derive relative XYZ and motion."""
    data, _ = features_and_missing(raw, start, count, mask_all_copies=mask_all_copies)
    return data


def features_and_missing(raw, start, count, *, mask_all_copies=False):
    """Return model features and the synthetic frame mask on the aligned time axis."""
    if count not in FRAME_COUNTS or not 0 <= start <= OCCLUSION_PREFIX - count:
        raise ValueError(f'Invalid frame window: start={start}, count={count}')

    # CTR-GCN archives zero-fill absent actor slots. Test per actor rather than
    # per joint: the centered reference joint can legitimately be at the origin.
    observed = np.any(raw != 0, axis=(0, 2))  # T, M
    frames = np.flatnonzero(observed.any(axis=1))
    if not frames.size:
        raise ValueError('Empty NTU skeleton sequence')
    source = np.arange(ALIGNED_FRAMES) % (frames[-1] + 1)
    visible = observed[source]
    if mask_all_copies:
        missing = np.isin(source, source[start:start + count])
    else:
        missing = np.zeros(ALIGNED_FRAMES, dtype=bool)
        missing[start:start + count] = True
    visible[missing] = False

    features = np.empty((9, ALIGNED_FRAMES, raw.shape[2], raw.shape[3]), dtype=np.float32)
    xyz, relative, motion = features[:3], features[3:6], features[6:]
    xyz[:] = raw[:, source]
    xyz *= visible[:, None, :]
    relative[:] = xyz - xyz[:, :, REFERENCE_JOINT:REFERENCE_JOINT + 1]
    motion[:, :-1] = xyz[:, 1:] - xyz[:, :-1]
    motion[:, :-1] *= (visible[1:] & visible[:-1])[:, None, :]
    motion[:, -1] = 0
    return features, missing


class Feeder(JointFeeder):
    def __init__(self, data_path, split, debug=False, rotation_radians=0.0):
        if not np.isfinite(rotation_radians) or rotation_radians < 0:
            raise ValueError('The rotation limit must be finite and nonnegative.')
        if rotation_radians and split not in ('train', 'development'):
            raise ValueError('Random rotation is only available for training.')
        self.rotation_radians = rotation_radians
        super().__init__(data_path=data_path, split=split, debug=debug)

    def __getitem__(self, index):
        return self.window_sample(index, 0, 0)

    def window_sample(self, index, start, count, *, mask_all_copies=False, include_missing=False):
        raw = self.raw_sample(index)
        if self.rotation_radians:
            raw = random_rot(raw.astype(np.float32, copy=False), theta=self.rotation_radians).numpy()
        data, missing = features_and_missing(raw, start, count, mask_all_copies=mask_all_copies)
        sample = (data, self.label[index], index)
        return (*sample, missing) if include_missing else sample


class OccludedFrames(Dataset):
    def __init__(self, feeder, starts, count, *, mask_all_copies=False, include_missing=False):
        self.feeder = feeder
        self.starts = starts
        self.count = count
        self.mask_all_copies = mask_all_copies
        self.include_missing = include_missing

    def __len__(self):
        return len(self.feeder)

    def __getitem__(self, index):
        return self.feeder.window_sample(index, self.starts[index], self.count,
                                         mask_all_copies=self.mask_all_copies, include_missing=self.include_missing)
