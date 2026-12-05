"""Inference-only controls for the selective Mamba-1 recurrence."""

from typing import NamedTuple

import torch
from torch.nn import functional as F


class ScanInputs(NamedTuple):
    current: torch.Tensor
    step_logits: torch.Tensor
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
    step_logits = F.linear(step, mamba.dt_proj.weight)
    return ScanInputs(current, step_logits.transpose(1, 2), write.transpose(1, 2),
                      read.transpose(1, 2), gate)


def scan(mamba, inputs, missing, rule):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    current, step_logits, write, read, gate = inputs
    bias = mamba.dt_proj.bias.float()
    if rule != 'standard':
        missing = missing[:, None, :]
        write = write.masked_fill(missing, 0)
        if rule == 'freeze':
            # Identity transition and zero write preserve the previous hidden state.
            step_logits = step_logits.masked_fill(missing, -torch.inf)
        elif rule == 'duration':
            # Cumulative elapsed step during a gap is base_step * (gap_tokens / 4)^2.
            age = missing_run_length(missing).clamp_min(1)
            elapsed_step = F.softplus(bias)[None, :, None] * (2 * age - 1) / 16
            # Invert softplus for the gap so the kernel still handles observed tokens normally.
            gap_logits = elapsed_step + torch.log(-torch.expm1(-elapsed_step)) - bias[None, :, None]
            step_logits = torch.where(missing, gap_logits, step_logits)
        elif rule != 'write_only':
            raise ValueError(f'Unknown state update rule: {rule}')
    output = selective_scan_fn(
        current.contiguous(), step_logits.contiguous(), -mamba.A_log.float().exp(),
        write.contiguous(), read.contiguous(), D=mamba.D.float(), z=gate.contiguous(),
        delta_bias=bias, delta_softplus=True,
    )
    return mamba.out_proj(output.transpose(1, 2))


def check_standard_scan(mamba, tokens, explicit):
    """Compare the shared scan with the upstream unfused Mamba-1 forward in FP32."""
    fast_path = mamba.use_fast_path
    mamba.use_fast_path = False
    try:
        native = mamba(tokens)
    finally:
        mamba.use_fast_path = fast_path
    torch.testing.assert_close(explicit, native, atol=0.0003, rtol=0.0002)


def isolate_gap(clean, occluded, missing):
    """Change scan inputs during the gap, holding all other inputs identical."""
    return ScanInputs(*(torch.where(missing[:, None, :], damaged, intact)
                        for intact, damaged in zip(clean, occluded)))
