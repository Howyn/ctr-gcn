"""Deterministic validation perturbations after temporal sampling. No model masks."""

import torch
from torch.nn import functional as F

from model.joint_asu import body_scale


CONDITIONS = {'clean': 0., 'gauss_02': .02, 'gauss_05': .05, 'gauss_10': .10,
              'shift_20': .20, 'shift_40': .40, 'shift_60': .60,
              'velocity': .05, 'rotate_arm': 60.}
SEED = 2026


def perturb(x, ids, name, *, seed=SEED):
    """Per-source seeds pair levels and models, independent of batching and order."""
    strength = CONDITIONS[name]
    if name == 'clean':
        return x
    if x.device.type != 'cpu' or x.shape[1:] != (3, 64, 25, 2) or len(x) != len(ids):
        raise ValueError('Expected one source index per CPU 64-frame NTU clip.')
    p = x.permute(0, 4, 2, 3, 1).clone(memory_format=torch.contiguous_format)
    present = p.abs().sum((-1, -2)) > 0
    scales = body_scale(p)
    if name.startswith('gauss') or name == 'velocity':
        eps = torch.stack([torch.randn(p.shape[1:], generator=torch.Generator().manual_seed(
            seed + 1000003 * int(i))) for i in ids])
        if name == 'velocity':
            speed = p.diff(dim=2).norm(dim=-1)
            speed *= (present[:, :, 1:] & present[:, :, :-1])[..., None]
            speed = F.pad(speed, (0, 0, 1, 0))
            eps *= (speed / speed.square().mean((2, 3), keepdim=True).sqrt().clamp_min(1e-5)
                    ).clamp_max(3)[..., None]
        p += strength * scales[..., None] * eps
    else:
        for k, source in enumerate(ids):
            gen = torch.Generator().manual_seed(seed + 1000003 * int(source) + 1)
            start = int(torch.randint(57, (), generator=gen))
            # Same 8-frame interval in both actors. Empty actor frames restored below.
            segment = p[k, :, start:start + 8]
            if name == 'rotate_arm':
                theta = torch.deg2rad(p.new_tensor(strength))
                c, s = theta.cos(), theta.sin()
                # Rotate the left wrist, hand, fingertip and thumb about the elbow.
                joints = [6, 7, 21, 22]
                origin = segment[:, :, 5:6, :2]
                dx, dy = (segment[:, :, joints, :2] - origin).unbind(-1)
                segment[:, :, joints, :2] = origin + torch.stack((c*dx - s*dy, s*dx + c*dy), -1)
            else:
                joints = torch.randperm(25, generator=gen)[:3]
                offset = F.normalize(torch.randn(2, 1, 3, 3, generator=gen), dim=-1)
                segment[:, :, joints] += strength * scales[k, ..., None] * offset
    return (p * present[..., None, None]).permute(0, 4, 2, 3, 1).contiguous()


def median_filter(x):
    """Three-frame coordinate median, preserving boundaries and absent slots."""
    filtered = x.clone()
    active = x.abs().sum((1, 3)) > 0
    ok = active.unfold(1, 3, 1).all(-1)
    filtered[:, :, 1:-1] = torch.where(ok[:, None, :, None, :],
        x.unfold(2, 3, 1).median(-1).values, x[:, :, 1:-1])
    return filtered
