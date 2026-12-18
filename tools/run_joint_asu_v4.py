"""Matched 8-epoch single-lag and multi-lag selective Mamba pilot."""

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

from model.joint_asu_v4 import Model
from tools import run_joint_asu_pilot as pilot
from tools import run_joint_asu_v2 as v2
from tools import run_joint_asu_v3 as v3
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown


OUT = pilot.OUT.with_name('joint_asu_v4_pilot8')
ARMS = ('single', 'full')
VARIANTS = {
    'baseline': ('standard', 'standard'),
    'median': ('standard', 'standard'),
    'xyz': ('standard', 'xyz'),
    'feature_trained': ('control', 'features'),
    'single_trained': ('single', 'single'),
    'off': ('full', 'standard'),
    'features': ('full', 'features'),
    'scan': ('full', 'scan'),
    'single': ('full', 'single'),
    'selection_only': ('full', 'selection_only'),
    'write_only': ('full', 'write_only'),
    'full': ('full', 'full'),
}
CONTRASTS = ('feature_trained', 'single_trained', 'features', 'single', 'xyz', 'baseline')


def feature_control(path, cfg, receipt, device):
    """Load the independently trained control, never the V3 adaptive-write weights."""
    proof = json.loads((path/'verified.json').read_text())
    hashes = {}
    for name in ('settings.json', 'features.pt', 'predictions.npz', 'drift_source_ids.npy'):
        hashes[name] = digest(path/name)
        if hashes[name] != proof['sha256'][name]:
            raise ValueError(f'Changed V3 artifact: {name}')
    settings = json.loads((path/'settings.json').read_text())
    expected = dict(cfg, commit='2cfb16b7df45cbefad7b4fbfa42f8a60881325a9',
                    v1_sha256=receipt['sha256'], algorithm='joint_write_v3',
                    variants={k:list(v) for k,v in v3.VARIANTS.items()},
                    trained_arms=list(v3.ARMS), sweep=list(v3.GAINS))
    if (any(settings.get(k) != v for k,v in expected.items())
            or proof['validation_samples'] != receipt['validation_samples']):
        raise ValueError('V3 control and V1 settings differ.')
    ckpt = torch.load(path/'features.pt', map_location='cpu', weights_only=True)
    if (ckpt['arm'] != 'features' or ckpt['epoch'] != len(pilot.LR)
            or ckpt['settings'] != settings):
        raise ValueError('Invalid independent feature-only checkpoint.')
    model = v2.Model()
    model.load_state_dict(ckpt['model'], strict=True)
    return model.to(device).eval(), hashes


@torch.inference_mode()
def check_motion(device):
    model = Model().to(device).eval()
    x = torch.randn(2, 3, 64, 25, 2, device=device)
    x[0, :, :, :, 1] = 0
    for arm, mode in VARIANTS.values():
        if arm == 'full' and not model(x,mode).isfinite().all():
            raise RuntimeError(f'Non-finite V4 {mode} output.')
    for unit in model.motion:
        unit.mix.weight.zero_()
    # With zero motion projection both new models reduce to the feature-only path.
    reference = model(x, 'features')
    for arm in ARMS:
        torch.testing.assert_close(model(x,arm), reference, atol=3e-4, rtol=2e-4)
    print('Zero-motion equivalence passed. Added parameters per model:',
          sum(p.numel() for p in model.motion.parameters()))


def replay(path, pred, val):
    return v3.replay_check(path, pred, val,
                           {k:k for k in ('baseline','median','xyz','feature_trained')})


def report(pred, val, out):
    rows = v3.paired_rows(pred, val.label, keys=CONTRASTS)
    hashes = {'paired.csv': v3.save_checked(out/'paired.csv', rows)}
    summary, _ = pilot.comparisons(pred, val.label, VARIANTS)
    compact = []
    for s, p in zip(summary, rows):
        row = dict(condition=s['condition'])
        for k in ('feature_trained', 'single_trained', 'full'):
            row[k] = round(s[k], 4)
        for k in ('feature_trained', 'single_trained', 'features'):
            for suffix in ('pp','lo','hi'):
                name = f'{k}_{suffix}'
                row[name] = p[name]
        compact.append(row)
        if s['condition'] in ('clean', 'gauss_mean', 'shift_mean'):
            print(f"{s['condition']}: full {s['full']:.3f}%, "
                  f"vs trained feature-only {p['feature_trained_pp']:+.3f} pp, "
                  f"vs trained single-lag {p['single_trained_pp']:+.3f} pp, "
                  f"vs same weights motion off {p['features_pp']:+.3f} pp")
    hashes['mamba_effect.csv'] = v3.save_checked(out/'mamba_effect.csv', compact)
    return hashes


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
    print('Verifying NTU60, V1 standard and independent V3 feature-only controls.')
    cfg, receipt = v2.source_info(args.v1, digest(args.data, show_progress=True))
    control, control_hashes = feature_control(args.v3, cfg, receipt, device)
    models = {'standard': v2.restore(args.v1, cfg, 'standard', device), 'control': control}
    out = args.out
    settings = dict(cfg, commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,
                    text=True).strip(), v1_sha256=receipt['sha256'], v3_sha256=control_hashes,
                    variants={k:list(v) for k,v in VARIANTS.items()}, algorithm='joint_motion_v4',
                    lags={'single':[1,1,1], 'full':[1,2,4]}, trained_arms=list(ARMS),
                    primary='gauss_mean', contrasts=list(CONTRASTS))
    if (out/'settings.json').exists():
        if json.loads((out/'settings.json').read_text()) != settings:
            raise ValueError('Different V4 experiment exists. Use a fresh --out.')
    elif any(out.iterdir()):
        raise ValueError('Nonempty V4 directory without settings.')
    print('Checking official Mamba, BF16 gradients, and intervention paths.')
    pilot.preflight(device, cfg['batch'], Model, ARMS)
    check_motion(device)
    gc.collect()
    torch.cuda.empty_cache()
    if args.smoke_only:
        return
    pilot.write_json(out/'settings.json', settings)
    train, val = pilot.split_data(args.data)
    print(f'Clean development {len(train)}, validation {len(val)}.')
    with np.load(args.v3/'predictions.npz') as previous:
        if (receipt['validation_samples'] != len(val)
                or not np.array_equal(previous['source'], val.indices)
                or not np.array_equal(previous['labels'], val.label)):
            raise ValueError('Validation indices or labels changed.')
    for arm in ARMS:
        models[arm] = pilot.fit(arm, train, settings, out, device, Model)
    del train
    pilot.evaluate(models, val, out, device, cfg['batch'], VARIANTS, v2.MODES)
    hashes = pilot.verify(out, val, settings, VARIANTS, ARMS, v2.MODES)
    if not np.array_equal(np.load(args.v3/'drift_source_ids.npy'), np.load(out/'drift_source_ids.npy')):
        raise ValueError('Drift sample IDs changed.')
    with np.load(out/'predictions.npz') as pred:
        changed = replay(args.v3, pred, val)
        hashes.update(report(pred, val, out))
    if any(digest(out/k) != expected for k, expected in hashes.items()):
        raise RuntimeError('Results changed during verification.')
    pilot.write_json(out/'verified.json', dict(sha256=hashes, validation_samples=len(val),
                                               replay_changed_predictions=changed))
    print(f'Both runs verified. Max changed control predictions per condition: {max(changed.values())}.')
    print(f'Saved: {out}/mamba_effect.csv')
    if args.shutdown:
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--v1', type=Path, default=pilot.OUT)
    parser.add_argument('--v3', type=Path, default=v3.OUT)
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
            parser.error('V4 already completed. No shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
