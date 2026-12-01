"""Inference-only controls for the selective Mamba-1 recurrence."""

from typing import NamedTuple

import torch
from torch.nn import functional as F


class ScanInputs(NamedTuple):
    current: torch.Tensor
    step: torch.Tensor
    write: torch.Tensor
    read: torch.Tensor
    gate: torch.Tensor


def token_mask(frame_missing, tokens, people):
    # CTR-GCN downsamples twice. Only fully missing four-frame bins close the gate.
    batch, frames = frame_missing.shape
    if frames != 4 * tokens:
        raise ValueError('Expected four input frames for each Mamba token')
    return frame_missing.reshape(batch, tokens, 4).all(-1).repeat_interleave(people, dim=0)


def missing_run_length(missing):
    time = torch.arange(1, missing.shape[-1] + 1, device=missing.device)
    last_observed = torch.where(missing, 0, time).cummax(-1).values
    return time - last_observed


def prepare_scan(mamba, tokens):
    from causal_conv1d import causal_conv1d_fn

    source, gate = mamba.in_proj(tokens).transpose(1, 2).contiguous().chunk(2, dim=1)
    current = causal_conv1d_fn(x=source.contiguous(), weight=mamba.conv1d.weight[:, 0, :],
                               bias=mamba.conv1d.bias, activation=mamba.activation)
    projected = mamba.x_proj(current.transpose(1, 2))
    step, write, read = projected.split((mamba.dt_rank, mamba.d_state, mamba.d_state), dim=-1)
    step = F.linear(step, mamba.dt_proj.weight).float() + mamba.dt_proj.bias.float()
    return ScanInputs(current, F.softplus(step).transpose(1, 2), write.transpose(1, 2),
                      read.transpose(1, 2), gate)


def scan(mamba, inputs, missing, rule):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    current, step, write, read, gate = inputs
    if rule != 'standard':
        missing = missing[:, None, :]
        write = write.masked_fill(missing, 0)
        if rule == 'freeze':
            # Identity transition and zero write preserve the previous hidden state.
            step = step.masked_fill(missing, 0)
        elif rule == 'duration':
            # Cumulative elapsed step during a gap is base_step * (gap_tokens / 4)^2.
            age = missing_run_length(missing)
            base_step = F.softplus(mamba.dt_proj.bias.float())[None, :, None]
            step = torch.where(missing, base_step * (2 * age - 1) / 16, step)
        else:
            raise ValueError(f'Unknown state update rule: {rule}')
    output = selective_scan_fn(
        current.contiguous(), step.to(current.dtype).contiguous(), -mamba.A_log.float().exp(),
        write.contiguous(), read.contiguous(), D=mamba.D.float(), z=gate.contiguous(),
    )
    return mamba.out_proj(output.transpose(1, 2))


def isolate_gap(clean, occluded, missing):
    """Change scan inputs during the gap, holding all other inputs identical."""
    return ScanInputs(*(torch.where(missing[:, None, :], damaged, intact)
                        for intact, damaged in zip(clean, occluded)))
