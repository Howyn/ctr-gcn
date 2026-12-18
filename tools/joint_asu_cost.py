"""Count major contractions and time the actual offline CUDA inference paths."""
from collections import Counter
from statistics import median

import torch
from torch import nn

from feeders.joint_noise import median_filter
from model.ctrgcn import CTRGC


@torch.inference_mode()
def contractions(model, mode, x):
    """Per clip. Count actual projections, including repeated V4 selection maps."""
    if x.shape != (1, 3, 64, 25, 2):
        raise ValueError('Expected one 64-frame clip.')
    counts = Counter()

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            counts['spatial_conv'] += output.numel() * module.weight[0].numel()
        elif isinstance(module, CTRGC):
            counts['graph'] += output.numel() * output.shape[-1]
        elif isinstance(module, nn.Linear):
            counts['linear'] += output.numel() * module.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Linear, nn.Conv2d, CTRGC))]
    try:
        model(x, mode)
    finally:
        for handle in handles:
            handle.remove()
    # prepare_scan uses functional projections and a fused depthwise conv.
    # x_proj and out_proj already went through the linear hooks.
    for i, block in enumerate(model.blocks):
        m = block.mamba
        tokens = 2 * 25 * (64 >> i)
        width = m.D.numel()
        counts['input_projection'] += tokens * m.in_proj.weight.numel()
        counts['causal_conv'] += tokens * m.conv1d.weight.numel()
        projections = 2 if mode in ('single', 'motion_only') else 1
        counts['step_projection'] += tokens * m.dt_proj.weight.numel() * projections
        counts['state_readout'] += tokens * width * m.d_state
        counts['state_elements'] += tokens * width * m.d_state
    counts['major_macs'] = sum(v for k, v in counts.items() if k != 'state_elements')
    return dict(counts)


@torch.inference_mode()
def profile(models, variants, x):
    results = []
    for name, (arm, mode) in variants.items():
        model = models[arm].eval()
        def forward():
            return model(median_filter(x) if name == 'median' else x, mode)
        counts = contractions(model, mode, x[:1])
        for _ in range(10):
            y = forward()
        if not torch.isfinite(y).all():
            raise FloatingPointError(name)
        torch.cuda.synchronize(x.device)
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        elapsed = []
        for _ in range(5):
            start.record()
            for _ in range(10):
                forward()
            stop.record()
            stop.synchronize()
            elapsed.append(start.elapsed_time(stop) / 10)
        ms = median(elapsed)
        results.append(dict(model=name, batch=len(x),
                            trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            stored_params=sum(p.numel() for p in model.parameters()),
                            batch_ms=round(ms, 4), clips_per_second=round(1000*len(x)/ms, 3),
                            **counts))
    return results
