"""Fixed V2 sweep, then matched feature-only and Mamba-write training runs."""

import argparse
import csv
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

from model.joint_asu_v3 import Model
from tools import run_joint_asu_pilot as pilot
from tools import run_joint_asu_v2 as v2
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown


OUT = pilot.OUT.with_name('joint_asu_v3_pilot8')
ARMS = ('features', 'full')
GAINS = (0., .25, .5, .75, 1.)
VARIANTS = {
    'baseline': ('standard', 'standard'),
    'median': ('standard', 'standard'),
    'xyz': ('standard', 'xyz'),
    'feature_trained': ('features', 'features'),
    'off': ('full', 'standard'),
    'features': ('full', 'features'),
    'scan': ('full', 'scan'),
    'constant': ('full', 'constant'),
    'shrink': ('full', 'shrink'),
    'detail': ('full', 'detail'),
    'full': ('full', 'full'),
}


def v2_source(source, cfg, receipt):
    previous = json.loads((source/'verified.json').read_text())
    for name in ('settings.json', 'full.pt', 'predictions.npz', 'drift_source_ids.npy'):
        if digest(source/name) != previous['sha256'][name]:
            raise ValueError(f'Changed V2 artifact: {name}')
    saved = json.loads((source/'settings.json').read_text())
    expected = dict(cfg, commit='c5e3da918ee0db486ab42b0d6a4cc1bb739bc311',
                    v1_commit=cfg['commit'], v1_sha256=receipt['sha256'],
                    variants={k:list(v) for k,v in v2.VARIANTS.items()}, algorithm='joint_residual_v2')
    if saved != expected or previous['validation_samples'] != receipt['validation_samples']:
        raise ValueError('V2 source does not match verified V1 data, model or schedule.')
    return saved, previous['sha256']


def replay_check(source, pred, ds, keys):
    changed = {}
    with np.load(source/'predictions.npz') as old:
        if not np.array_equal(old['source'], ds.indices) or not np.array_equal(old['labels'], ds.label):
            raise ValueError('Validation split changed.')
        for cond in pilot.CONDITIONS:
            for prev, current in keys.items():
                diff = old[f'{cond}_{prev}'] != pred[f'{cond}_{current}']
                changed[f'{cond}_{prev}'] = int(diff.sum())
                if diff.mean() > .01:
                    raise RuntimeError(f'Previous run replay discrepancy >1% for {cond}/{prev}')
    return changed


def sweep(source, saved, ds, out, device):
    checkpoint = torch.load(source/'full.pt', weights_only=True, map_location='cpu')
    if (checkpoint['settings'] != saved or checkpoint['epoch'] != len(pilot.LR)
            or checkpoint['arm'] != 'full'):
        raise ValueError('Invalid V2 weights.')
    model = v2.Model().to(device).eval()
    model.load_state_dict(checkpoint['model'])
    variants = {f'gain_{round(a*100)}': ('v2', a) for a in GAINS}
    print('V2 fixed-checkpoint scan strength sweep. These scores do not tune the V3 training runs.')
    pred = pilot.predict({'v2': lambda x, a: model(x, 'full', gain=a)},
                         ds, device, saved['batch'], variants)
    np.savez_compressed(out/'sweep.npz', source=ds.indices, labels=ds.label, **pred)
    return replay_check(source, pred, ds, {'features':'gain_0', 'full':'gain_100'})


def sweep_rows(pred, ds):
    if not np.array_equal(pred['source'], ds.indices) or not np.array_equal(pred['labels'], ds.label):
        raise ValueError('Missing sweep sample alignment.')
    rows = []
    for k in pilot.CONDITIONS:
        row = {'condition': k}
        for gain in GAINS:
            key = f'gain_{round(gain*100)}'
            values = pred[f'{k}_{key}']
            if values.shape != ds.label.shape or not ((values >= 0) & (values < 60)).all():
                raise ValueError('Invalid sweep predictions.')
            row[key] = 100 * float((values == ds.label).mean())
        rows.append(row)
    for group in ('gauss','shift'):
        selected = [r for r in rows if r['condition'].startswith(group+'_')]
        rows.append(dict(condition=group+'_mean', **{
            k: float(np.mean([r[k] for r in selected])) for k in rows[0] if k != 'condition'}))
    return rows


def paired_rows(pred, labels, repeats=2000, *,
                keys=('baseline', 'median', 'xyz', 'feature_trained', 'features')):
    """Resample clips, keeping levels together. No inference over training seeds."""
    def hits(cond, key):
        return (pred[f'{cond}_{key}'] == labels).astype(float)

    groups = {k: [k] for k in pilot.CONDITIONS}
    for group in ('gauss', 'shift'):
        groups[group+'_mean'] = [k for k in pilot.CONDITIONS if k.startswith(group+'_')]
    scores = []
    for conds in groups.values():
        for key in keys:
            scores.append(np.mean([hits(c,'full') - hits(c,key) for c in conds], axis=0))
    scores = np.array(scores) * 100
    rng = np.random.default_rng(2026)
    boot = []
    for i in range(0, repeats, 100):
        ids = rng.integers(len(labels), size=(min(100,repeats-i),len(labels)))
        counts = np.stack([np.bincount(row, minlength=len(labels)) for row in ids])
        boot.append(counts @ scores.T / len(labels))
    intervals = np.percentile(np.concatenate(boot), [2.5,97.5], axis=0)
    rows = []
    for group in groups:
        row = {'condition': group}
        for key in keys:
            j = len(rows)*len(keys)+keys.index(key)
            row[key+'_pp'] = round(float(scores[j].mean()), 4)
            row[key+'_lo'] = round(float(intervals[0,j]), 4)
            row[key+'_hi'] = round(float(intervals[1,j]), 4)
        rows.append(row)
    return rows


def save_checked(path, rows):
    pilot.write_csv(path, rows)
    with path.open(newline='', encoding='utf8') as stream:
        if list(csv.DictReader(stream)) != [{k:str(v) for k,v in row.items()} for row in rows]:
            raise ValueError(f'Bad CSV: {path}')
    return digest(path)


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
    print('Checking NTU60 and verified pilot files.')
    cfg, receipt = v2.source_info(args.v1, digest(args.data, show_progress=True))
    saved, old_hashes = v2_source(args.v2, cfg, receipt)
    out = args.out
    settings = dict(cfg, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                    text=True).strip(), v1_sha256=receipt['sha256'], v2_sha256=old_hashes,
                    variants={k:list(v) for k,v in VARIANTS.items()}, algorithm='joint_write_v3',
                    sweep=list(GAINS), trained_arms=list(ARMS))
    if (out/'settings.json').exists():
        if json.loads((out/'settings.json').read_text()) != settings:
            raise ValueError('Incompatible V3 run. Use a fresh --out.')
    elif any(out.iterdir()):
        raise ValueError('Nonempty V3 output without settings.')
    print('Checking official Mamba and gradients of both training paths.')
    pilot.preflight(device, cfg['batch'], Model, ARMS)
    v2.check_identity(device)
    with torch.no_grad():
        trial = Model().to(device).eval()
        x = torch.randn(2, 3, 64, 25, 2, device=device)
        x[0] = 0
        for arm, mode in VARIANTS.values():
            if arm == 'full' and not trial(x, mode).isfinite().all():
                raise RuntimeError(f'Non-finite V3 output for {mode}.')
        for gate in trial.write_residuals:
            for parameter in gate.parameters():
                parameter.zero_()
        torch.testing.assert_close(trial(x,'full'), trial(x,'features'), atol=3e-4, rtol=2e-4)
        del trial
    gc.collect()
    torch.cuda.empty_cache()
    if args.smoke_only:
        return
    pilot.write_json(out/'settings.json', settings)
    train, val = pilot.split_data(args.data)
    print(f'Clean development {len(train)}, validation {len(val)}.')
    changed = sweep(args.v2, saved, val, out, device)
    with np.load(out/'sweep.npz') as pred:
        extra = {'sweep.csv': save_checked(out/'sweep.csv', sweep_rows(pred, val)),
                 'sweep.npz': digest(out/'sweep.npz')}
    models = {'standard': v2.restore(args.v1, cfg, 'standard', device)}
    for arm in ARMS:
        # Same seed, sample order, schedule, independent initializations. No gate in control.
        cls = v2.Model if arm == 'features' else Model
        models[arm] = pilot.fit(arm, train, settings, out, device, cls)
    del train
    pilot.evaluate(models, val, out, device, cfg['batch'], VARIANTS, v2.MODES)
    hashes = pilot.verify(out, val, settings, VARIANTS, ARMS, v2.MODES)
    if not np.array_equal(np.load(args.v2/'drift_source_ids.npy'), np.load(out/'drift_source_ids.npy')):
        raise ValueError('Drift sample IDs changed.')
    with np.load(out/'predictions.npz') as pred:
        changed.update(replay_check(args.v2, pred, val, {k:k for k in ('baseline','median','xyz')}))
        extra['paired.csv'] = save_checked(out/'paired.csv', paired_rows(pred, val.label))
    hashes.update(extra)
    if any(digest(out/k) != expected for k, expected in hashes.items()):
        raise RuntimeError('Results changed during verification.')
    pilot.write_json(out/'verified.json', dict(sha256=hashes, validation_samples=len(val),
                                               replay_changed_predictions=changed))
    print(f'Verified both V3 trainings and replay. Results saved to {out}')
    if args.shutdown:
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--v1', type=Path, default=pilot.OUT)
    parser.add_argument('--v2', type=Path, default=v2.OUT)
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
            parser.error('V3 already completed. No shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
