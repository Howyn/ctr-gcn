"""Reuse verified v1 controls; train only the 8-epoch residual correction model."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_asu_v2 import Model, corrected_scan
from model.mamba_frame_state import prepare_scan
from tools import run_joint_asu_pilot as pilot
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown


OUT = pilot.OUT.with_name('joint_asu_v2_pilot8')
MODES = ('standard', 'features', 'scan', 'full')
VARIANTS = {
    'baseline': ('standard', 'standard'),
    'median': ('standard', 'standard'),
    'xyz': ('standard', 'xyz'),
    'v1': ('v1', 'full'),
    'off': ('full', 'standard'),
    'features': ('full', 'features'),
    'scan': ('full', 'scan'),
    'value': ('full', 'value'),
    'controls': ('full', 'controls'),
    'fixed': ('full', 'fixed'),
    'full': ('full', 'full'),
}


def source_info(source, data_sha256, *, standard_only=False):
    receipt = json.loads((source/'verified.json').read_text())
    hashes = receipt['sha256']
    files = ('settings.json', 'standard.pt', 'predictions.npz')
    if not standard_only:
        files += ('full.pt', 'drift_source_ids.npy')
    for name in files:
        if digest(source/name) != hashes[name]:
            raise ValueError(f'Changed v1 artifact: {name}')
    cfg = json.loads((source/'settings.json').read_text())
    expected = dict(commit='f61b133b9ae04bf30bceadc44cfbd63504f0b97a',
                    dataset='NTU60 X-Sub development/validation', data_sha256=data_sha256,
                    train_seed=pilot.TRAIN_SEED, noise_seed=pilot.SEED, lr=list(pilot.LR),
                    epochs=len(pilot.LR), optimizer='AdamW', weight_decay=.01, frames=64,
                    conditions=pilot.CONDITIONS, variants={k:list(v) for k,v in pilot.VARIANTS.items()})
    if cfg['batch'] not in (16, 32) or any(cfg.get(k) != v for k,v in expected.items()):
        raise ValueError('Expected the original joint_asu_pilot8 settings and dataset.')
    return cfg, receipt


def restore(source, cfg, arm, device):
    checkpoint = torch.load(source/f'{arm}.pt', map_location='cpu', weights_only=True)
    if (checkpoint['settings'] != cfg or checkpoint['arm'] != arm
            or checkpoint['epoch'] != len(pilot.LR)):
        raise ValueError('v1 checkpoint metadata mismatch.')
    # The standard network has the same weights. V2 adds an XYZ-only control.
    model = Model() if arm == 'standard' else pilot.Model()
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def check_identity(device):
    model = Model().to(device).eval()
    for block in model.blocks:
        m = block.mamba
        tokens = torch.randn(8, 64, m.d_model, device=device)
        ones = torch.ones(8, 1, 64, device=device)
        actual = corrected_scan(m, prepare_scan(m, tokens), ones, ones, 'full')
        torch.testing.assert_close(actual, m(tokens), atol=3e-4, rtol=2e-4)
    x = torch.randn(3, 3, 64, 25, 2, device=device)
    x[0, :, :, :, 1] = 0
    x[1] = 0
    for arm, mode in VARIANTS.values():
        if arm != 'v1' and not model(x, mode).isfinite().all():
            raise ValueError(f'Preflight failed: {mode}')
    print('V2 all-trusted scan matched upstream Mamba. All interventions finite.')


def check_replay(source, out):
    if not np.array_equal(np.load(source/'drift_source_ids.npy'), np.load(out/'drift_source_ids.npy')):
        raise ValueError('State diagnostics are not paired.')
    replay = {}
    with np.load(source/'predictions.npz') as old, np.load(out/'predictions.npz') as new:
        for key in ('source', 'labels'):
            if not np.array_equal(old[key], new[key]):
                raise ValueError(f'Validation mismatch: {key}')
        for cond in pilot.CONDITIONS:
            for old_key, key in [('baseline', 'baseline'), ('median', 'median'), ('full', 'v1')]:
                changed = old[f'{cond}_{old_key}'] != new[f'{cond}_{key}']
                replay[f'{cond}_{key}'] = int(changed.sum())
                if changed.mean() > .01:
                    raise RuntimeError(f'Over 1% replay disagreement for {cond} {key}. Inspect predictions.')
    return replay


def run(args):
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 support required.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if args.shutdown:
        check_shutdown_command(pilot.SHUTDOWN)
    print('Validating v1 controls, settings, and NTU60 data.')
    cfg, receipt = source_info(args.source, digest(args.data, show_progress=True))
    out = args.out
    settings = dict(cfg, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                    text=True).strip(), v1_commit=cfg['commit'], v1_sha256=receipt['sha256'],
                    variants={k:list(v) for k,v in VARIANTS.items()}, algorithm='joint_residual_v2')
    if (out/'settings.json').exists():
        if json.loads((out/'settings.json').read_text()) != settings:
            raise RuntimeError('Incompatible v2 output. Use a fresh --out.')
    elif any(out.iterdir()):
        raise RuntimeError('Nonempty v2 output without settings.')
    print('Checking CUDA and BF16 gradients.')
    pilot.preflight(device, cfg['batch'], Model)
    check_identity(device)
    gc.collect()
    torch.cuda.empty_cache()
    if args.smoke_only:
        return
    pilot.write_json(out/'settings.json', settings)
    train, val = pilot.split_data(args.data)
    print(f'Clean development {len(train)}, validation {len(val)}.')
    with np.load(args.source/'predictions.npz') as old:
        if (receipt['validation_samples'] != len(val) or not np.array_equal(old['source'], val.indices)
                or not np.array_equal(old['labels'], val.label)):
            raise ValueError('v1 validation partition mismatch.')
    models = {'standard': restore(args.source, cfg, 'standard', device),
              'v1': restore(args.source, cfg, 'full', device)}
    print('Standard and v1 weights verified. Training only V2 from scratch.')
    models['full'] = pilot.fit('full', train, settings, out, device, Model)
    del train
    pilot.evaluate(models, val, out, device, cfg['batch'], VARIANTS, MODES)
    hashes = pilot.verify(out, val, settings, VARIANTS, ('full',), MODES)
    replay = check_replay(args.source, out)
    pilot.write_json(out/'verified.json', dict(sha256=hashes, validation_samples=len(val),
                                               replay_changed_predictions=replay))
    print(f'Verified V2, max old-control prediction changes per condition: {max(replay.values())}.')
    print(f'Saved {out}/summary.csv and comparison.csv')
    if args.shutdown:
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--source', type=Path, default=pilot.OUT)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', type=int, default=0)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--smoke-only', action='store_true')
    flags.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint pilot is running.')
        if (args.out/'verified.json').exists() and not args.smoke_only:
            parser.error('V2 already completed. No shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
