"""Offline joint residual correction and Mamba selection stabilization."""

import torch
from torch.nn import functional as F

from model.joint_asu import Model as Pilot, joint_scan, trace_states
from model.mamba_frame_state import prepare_scan


def correct(x, confidence, active, width=5, *, gain=1.):
    """Keep the local level, attenuate only its residual. All tensors N,C,T."""
    # Keep the reference well conditioned even for dense jitter. The target
    # confidence controls the blend separately from neighbour support.
    def pool(z):
        return F.avg_pool1d(z, width, 1, width // 2, count_include_pad=False)

    support = (.2 + .8 * confidence) * active
    ref = pool(x.float() * support) / pool(support).clamp_min(1e-6)
    strength = (1 - confidence) * active * gain
    return (x.float() + strength * (ref - x.float())).to(x.dtype)


def scan_confidence(mamba, confidence, active):
    # The causal conv mixes the previous d_conv tokens into this write.
    # Map observation reliability to the same receptive field.
    width = mamba.conv1d.kernel_size[0]
    def causal_sum(x):
        return F.avg_pool1d(F.pad(x, (width-1, 0)), width, 1) * width

    past = causal_sum(confidence * active) / causal_sum(active).clamp_min(1.)
    return .5 * (past + confidence)


def corrected_scan(mamba, raw, confidence, active, mode, trace=None, *, gain=1.):
    """Use distinct support for scan content and input-dependent parameters."""
    r = scan_confidence(mamba, confidence, active)
    fields = raw
    if mode != 'controls':
        fields = fields._replace(current=correct(raw.current, r, active, 3, gain=gain))
    if mode != 'value':
        # Longer consensus for the retention logits, input and readout maps.
        fields = fields._replace(step_logits=correct(raw.step_logits, r, active, gain=gain),
                                 write=correct(raw.write, r, active, gain=gain),
                                 read=correct(raw.read, r, active, gain=gain))
    if trace is not None:
        trace.append(trace_states(mamba, fields, None))
    # Isolate recurrence changes from the direct Mamba path.
    return joint_scan(mamba, fields, None, direct=raw.current)


class Model(Pilot):
    """Same modules/initialization as v1; no additional parameters or noise labels."""
    def scan_block(self, index, raw, r, active, mode, trace, gain):
        return corrected_scan(self.blocks[index].mamba, raw, r, active, mode, trace, gain=gain)

    def forward(self, x, mode='full', trace=None, *, gain=1.):
        if mode == 'standard':
            return super().forward(x, mode, trace)
        if mode not in ('features', 'scan', 'value', 'controls', 'fixed', 'full', 'xyz'):
            raise ValueError(mode)
        n, _, t, v, m = x.shape
        p = x.permute(0, 4, 2, 3, 1).contiguous()
        with torch.autocast(x.device.type, enabled=False):
            r = self.consistency(p.float(), 'fixed' if mode in ('fixed', 'xyz') else 'full')
            active = (p.abs().sum((-1, -2)) > 0).float()[..., None].expand_as(r)
            # Also account for shared jitter after spatial mixing.
            r = .75 * r + .25 * r.mean(-1, keepdim=True)
            r = r.transpose(2, 3).reshape(n*m*v, 1, t)
            active = active.transpose(2, 3).reshape(n*m*v, 1, t)
        if mode == 'xyz':
            # Matched geometric smoother on coordinates, without any scan correction.
            q = correct(p.permute(0, 1, 3, 4, 2).reshape(-1, 3, t), r, active)
            return super().forward(q.view(n, m, v, 3, t).permute(0, 3, 4, 2, 1), 'standard')
        y = self.input_bn(p.permute(0, 1, 3, 4, 2).reshape(n, -1, t))
        y = y.view(n*m, v, 3, t).permute(0, 2, 3, 1).contiguous()
        for i, block in enumerate(self.blocks):
            if i:
                y = F.avg_pool2d(y, (2, 1))
                support = F.avg_pool1d(active, 2)
                r = torch.where(support > 0, F.avg_pool1d(r*active, 2) / support.clamp_min(.5), 1.)
                active = (support > 0).float()
            y = block.spatial(y)
            _, c, length, _ = y.shape
            tokens = y.permute(0, 3, 2, 1).reshape(-1, length, c)
            if mode != 'scan':
                tokens = correct(tokens.transpose(1, 2), r, active).transpose(1, 2)
            raw = prepare_scan(block.mamba, block.norm(tokens))
            capture = trace if i == 0 else None
            if mode == 'features':
                if capture is not None:
                    capture.append(trace_states(block.mamba, raw, None))
                result = joint_scan(block.mamba, raw, None)
            else:
                result = self.scan_block(i, raw, r, active, mode, capture, gain)
            y = (tokens + result).reshape(n*m, v, length, c).permute(0, 3, 2, 1).contiguous()
            y = F.silu(block.bn(y))
        return self.fc(y.mean((2, 3)).reshape(n, m, -1).mean(1))
