"""Offline, first-block interventions on a frozen joint Mamba checkpoint."""
import torch
from torch.nn import functional as F

from model.joint_asu import recurrent_terms, scan_terms
from model.joint_asu_v2 import correct, scan_confidence
from model.joint_reliable import xyz_prior
from model.mamba_frame_state import prepare_scan

CONTROLS = ('baseline', 'mean5', 'bone_only', 'curvature_only')
MODES = CONTROLS + ('xyz', 'delta', 'bc', 'value', 'feature', 'delta_post', 'delta_shift',
         'delta_raw', 'feature_post')


def shift_valid(weights, valid):
    """Rotate by half the eligible times per joint, preserving the exact multiset."""
    rank = valid.long().cumsum(-1) - 1
    n = valid.sum(-1, keepdim=True).clamp_min(1)
    t = torch.arange(weights.size(-1), device=weights.device)
    index = torch.where(valid, t, weights.size(-1)).sort(-1).values
    target = torch.where(valid, (rank + n // 2) % n, 0)
    src = index.gather(-1, target).clamp_max(weights.size(-1)-1)
    return torch.where(valid, weights.gather(-1, src), 0.)


def weights_for_scan(model, xyz, raw_r, active):
    # Re-estimate after coordinate correction. Do not reuse the pre-repair score.
    n, _, length, v, m = xyz.shape
    p = xyz.permute(0, 4, 2, 3, 1).contiguous()
    r = model.consistency(p, 'fixed')
    r = .75*r + .25*r.mean(-1, keepdim=True)
    r = r.transpose(2, 3).reshape(n*m*v, 1, length)
    valid = F.pad(active.unfold(-1, 3, 1).amin(-1), (1, 1)).bool()
    def strength(confidence):
        return valid * (1. - scan_confidence(model.blocks[0].mamba, confidence, active)).clamp(0, 1)
    post = strength(r)
    return {'uniform':valid.float(), 'raw':strength(raw_r), 'post':post,
            'shift':shift_valid(post, valid)}


def smooth(x, weight):
    """Linear blend with a [1,2,1]/4 temporal filter, no wrapping or gap bridging."""
    residual = .25*(x[..., :-2] + x[..., 2:] - 2*x[..., 1:-1])
    return x + F.pad(residual * weight[..., 1:-1], (1, 1))


def intervene(m, fields, dt, A, mode, weights):
    """Vary exactly one recurrent quantity. Hold direct D*u and z fixed."""
    target, _, key = mode.partition('_')
    w = weights[key or 'uniform']
    u = fields.current
    if target == 'delta':
        dt = smooth(dt, w)
    elif target == 'bc':
        fields = fields._replace(write=smooth(fields.write, w), read=smooth(fields.read, w))
    elif target == 'value':
        u = smooth(u, w)
    elif target not in ('xyz', 'feature'):
        raise ValueError(mode)
    return scan_terms(m, fields, u, dt, A), dt


@torch.inference_mode()
def probe(model, x, capture=None):
    """All arms share coordinate correction and the first spatial projection."""
    if model.training:
        raise ValueError('Use frozen evaluation mode.')
    n, _, t, v, people = x.shape
    xyz, raw_r, active = xyz_prior(model, x)
    weights = weights_for_scan(model, xyz, raw_r, active)
    if capture is not None:
        capture.update(raw_xyz=x.reshape(n, -1), corrected_xyz=xyz.reshape(n, -1),
                       post=weights['post'], shift=weights['shift'])
    y = model.input_bn(xyz.permute(0, 4, 3, 1, 2).reshape(n, -1, t))
    y = y.view(n*people, v, 3, t).permute(0, 2, 3, 1).contiguous()
    first = model.blocks[0]
    y = first.spatial(y)
    c = y.size(1)
    tokens = y.permute(0, 3, 2, 1).reshape(-1, t, c)
    m = first.mamba
    fields = prepare_scan(m, first.norm(tokens))
    dt, _, A = recurrent_terms(m, fields, None)
    # Giving every active sample confidence zero reduces correct() to the
    # same five-frame reference with uniform neighbour weights, no blending.
    coords = x.permute(0, 4, 3, 1, 2).reshape(-1, 3, t)
    mean = correct(coords, torch.zeros_like(active), active)
    mean = mean.view(n, people, v, 3, t).permute(0, 3, 4, 2, 1)
    outputs = {'baseline':model(x, 'standard'), 'mean5':model(mean, 'standard')}
    for cue, name in (('bone','bone_only'), ('motion','curvature_only')):
        outputs[name] = model(xyz_prior(model, x, cue=cue)[0], 'standard')
    for mode in MODES[len(CONTROLS):]:
        current, inputs, step = tokens, fields, dt
        if mode.startswith('feature'):
            w = weights['post' if mode == 'feature_post' else 'uniform']
            current = smooth(tokens.transpose(1, 2), w).transpose(1, 2).contiguous()
            inputs = prepare_scan(m, first.norm(current))
            step, _, _ = recurrent_terms(m, inputs, None)
        result, step = intervene(m, inputs, step, A, mode, weights)
        if capture is not None and mode in ('xyz', 'delta_post', 'delta_shift', 'delta_raw', 'delta'):
            capture[mode] = (step*active).reshape(n, -1)
        z = (current + result).reshape(n*people, v, t, c).permute(0, 3, 2, 1).contiguous()
        z = F.silu(first.bn(z))
        for layer in model.blocks[1:]:
            z = layer(F.avg_pool2d(z, (2, 1)), None, False, None)
        outputs[mode] = model.fc(z.mean((2, 3)).reshape(n, people, -1).mean(1))
    return outputs
