"""Matched NTU60 X-Sub training-only split: standard vs adaptive Mamba."""

import argparse
import copy
import csv
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu import Feeder, development_split
from feeders.joint_noise import CONDITIONS, SEED, median_filter, perturb
from model.joint_asu import Model, joint_scan
from model.mamba_frame_state import prepare_scan
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown


OUT = ROOT / 'work_dir/ntu60/xsub/joint_asu_pilot8'
SHUTDOWN = Path('/usr/bin/shutdown')
ARMS = ('standard', 'full')
LR = (.0005, .001, .001, .0009, .0007, .00045, .0002, .00008)
TRAIN_SEED = 1
VARIANTS = {
    'baseline': ('standard', 'standard'),
    'median': ('standard', 'standard'),
    'input': ('standard', 'input'),
    'fixed_on_baseline': ('standard', 'fixed'),
    'off': ('full', 'standard'),
    'bone': ('full', 'bone'),
    'motion': ('full', 'motion'),
    'fixed': ('full', 'fixed'),
    'write': ('full', 'write'),
    'full': ('full', 'full'),
}


def write_json(path, info):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_data(path):
    # Only load x_train once. Reuse the repository's fixed per-class holdout.
    train = Feeder(path, split='train', window_size=64, p_interval=[.5, 1.], random_rot=True)
    if train.data.shape != (40091, 3, 300, 25, 2) or len(train.label) != 40091 or (
            not np.array_equal(np.unique(train.label), np.arange(60))):
        raise ValueError('Expected the NTU60 CS training partition.')
    val = copy.copy(train)
    labels = train.label
    train.indices, val.indices = development_split(labels)
    for ds in (train, val):
        ds.label = labels[ds.indices]
        ds.sample_name = [f'train_{i}' for i in ds.indices]
    train.split, val.split = 'development', 'validation'
    val.p_interval, val.random_rot = [.95], False
    return train, val


def reset():
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)


def preflight(device, batch, model_cls=Model, arms=ARMS):
    reset()
    model = model_cls().to(device)
    # Check the exact recurrence and D/z path against upstream at full observation.
    for layer in model.blocks:
        m = layer.mamba
        u = torch.randn(8, 64, m.d_model, device=device)
        with torch.no_grad():
            args = prepare_scan(m, u)
            expected = m(u)
            for r in (None, torch.ones(8, 1, 64, device=device)):
                torch.testing.assert_close(joint_scan(m, args, r), expected, atol=3e-4, rtol=2e-4)
    for arm in arms:
        model.zero_grad(set_to_none=True)
        x = torch.randn(batch, 3, 64, 25, 2, device=device) * .1
        x[0, :, :, :, 1] = 0
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x, arm), torch.arange(batch, device=device) % model.fc.out_features)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        for param in [b.mamba.in_proj.weight for b in model.blocks] + (
                [model.consistency.adjust[-1].weight] if arm in ('features', 'full', 'single') else []):
            if param.grad is None or not param.grad.count_nonzero():
                raise RuntimeError(f'No gradient for {arm} in preflight.')
        if arm == 'full' and hasattr(model, 'write_residuals'):
            for gate in model.write_residuals:
                if gate.bias.grad is None or not gate.bias.grad.count_nonzero():
                    raise RuntimeError('Inactive Mamba write residual in preflight.')
        if arm in ('single', 'full', 'motion_only') and hasattr(model, 'motion'):
            for param in model.motion.parameters():
                if param.grad is None or not param.grad.count_nonzero():
                    raise RuntimeError(f'Inactive Mamba motion conditioning in {arm}.')
        if arm == 'reliable':
            for strength in model.strength:
                if strength.grad is None or not strength.grad.count_nonzero():
                    raise RuntimeError('Inactive state-update gate.')
    print(f'Native Mamba equivalence and BF16 backward passed, batch {batch}.')


def fit(arm, ds, settings, out, device, model_cls=Model, *, resumable=False, objective=None):
    path = out / f'{arm}.pt'
    rates = settings['lr'] if resumable else LR
    reset()
    model = model_cls().to(device)
    if arm == 'standard':
        model.consistency.requires_grad_(False)
    if path.exists():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['arm'] != arm or checkpoint['settings'] != settings or (
                checkpoint['epoch'] != len(rates)):
            raise ValueError(f'Incompatible checkpoint: {path}')
        model.load_state_dict(checkpoint['model'])
        print(f'Loaded {path}')
        return model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'{arm} trainable parameters: {sum(p.numel() for p in params):,}')
    opt = torch.optim.AdamW(params, lr=rates[0], weight_decay=.01)
    batch = settings['batch']
    batches = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True,
                         generator=torch.Generator().manual_seed(TRAIN_SEED),
                         drop_last=True, persistent_workers=not resumable)
    history = []
    restart = out / f'{arm}_resume.pt'
    if resumable and restart.exists():
        state = torch.load(restart, map_location='cpu', weights_only=True)
        history = state['history']
        if (state['arm'] != arm or state['settings'] != settings or not history
                or len(history) > len(rates)
                or [r['epoch'] for r in history] != list(range(1, len(history)+1))
                or [r['lr'] for r in history] != list(rates[:len(history)])):
            raise ValueError(f'Incompatible training progress: {restart}')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        write_csv(out / f'{arm}_epochs.csv', history)
        print(f'Restored {arm} after epoch {len(history)}.')
    for epoch, lr in enumerate(rates[len(history):], len(history)+1):
        if resumable:
            # Re-create shuffle and worker augmentation streams at each epoch boundary.
            batches.generator.manual_seed(TRAIN_SEED + 100003 * epoch)
        start = time.monotonic()
        opt.param_groups[0]['lr'] = lr
        loss_sum = hits = 0.
        model.train()
        print(f'{arm} epoch {epoch}/{len(rates)}, lr {lr:g}, {len(batches)} batches')
        for step, (x, y, _) in enumerate(batches, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, dtype=torch.long, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if objective is None:
                    logits = model(x, arm)
                    loss = F.cross_entropy(logits, y)
                else:
                    logits, loss = objective(model, x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{arm} nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
            opt.step()
            hits += (logits.detach().argmax(1) == y).sum().item()
            loss_sum += loss.item()
            if step == 1 or step % 200 == 0 or step == len(batches):
                elapsed = time.monotonic() - start
                print(f'  {step}/{len(batches)} loss {loss_sum/step:.4f}, '
                      f'train {100*hits/(step*batch):.2f}%, projected epoch '
                      f'{elapsed*len(batches)/step:.1f}s')
        seconds = time.monotonic() - start
        history.append(dict(epoch=epoch, lr=lr, train_top1=100*hits/(step*batch),
                            loss=loss_sum/step, seconds=seconds))
        if objective is not None:
            history[-1].update(objective.epoch_metrics())
        write_csv(out / f'{arm}_epochs.csv', history)
        if resumable:
            tmp = restart.with_suffix('.tmp')
            torch.save(dict(arm=arm, model=model.state_dict(), optimizer=opt.state_dict(),
                            history=history, settings=settings), tmp)
            tmp.replace(restart)
        eta = np.mean([row['seconds'] for row in history]) * (len(rates)-epoch) / 60
        print(f'{arm} epoch {epoch} finished in {seconds:.1f}s. '
              f'Estimated remaining for this arm: {eta:.1f} min (excludes evaluation).')
    tmp = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), settings=settings, arm=arm, epoch=len(rates)), tmp)
    tmp.replace(path)
    print(f'Saved {path}')
    return model.eval()


def comparisons(pred, labels, variants=VARIANTS):
    """Recompute all metrics from paired predictions rather than rounded rates."""
    summary, paired = [], []
    for cond in CONDITIONS:
        correct = {key: pred[f'{cond}_{key}'] == labels for key in variants}
        top1 = {key: 100 * float(hits.mean()) for key, hits in correct.items()}
        summary.append(dict(condition=cond, **top1))
        row = dict(condition=cond, samples=len(labels))
        for key in variants:
            if key in ('full', 'fixed_on_baseline', 'motion', 'bone'):
                continue
            row[f'full_vs_{key}_pp'] = top1['full'] - top1[key]
        if 'fixed_on_baseline' in variants:
            row['fixed_on_baseline_vs_baseline_pp'] = top1['fixed_on_baseline'] - top1['baseline']
        if 'features' in variants:
            row['scan_vs_off_pp'] = top1['scan'] - top1['off']
            row['features_vs_off_pp'] = top1['features'] - top1['off']
            row['interaction_pp'] = top1['full'] - top1['features'] - top1['scan'] + top1['off']
        row['fixed_errors'] = int((~correct['baseline'] & correct['full']).sum())
        row['new_errors'] = int((correct['baseline'] & ~correct['full']).sum())
        paired.append(row)
    for group in ('gauss', 'shift'):
        for rows in (summary, paired):
            selected = [row for row in rows if row['condition'].startswith(group + '_')]
            keys = variants if rows is summary else [k for k in selected[0] if k.endswith('_pp')]
            rows.append(dict(condition=group + '_mean',
                             **{k: float(np.mean([row[k] for row in selected])) for k in keys}))
    return summary, paired


@torch.inference_mode()
def diagnostics(model, val, device, modes=('standard', 'write', 'full'), *,
                conditions=('gauss_05', 'shift_40', 'rotate_arm')):
    """First layer actual recurrent states on a fixed small subset of active actors."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(val), min(128, len(val)), replace=False)
    clips = torch.stack([torch.as_tensor(val[i][0]) for i in idx])
    rows = []
    for cond in conditions:
        corrupted = perturb(clips, val.indices[idx], cond)
        for mode in modes:
            distances = []
            for x, noisy in zip(clips.split(4), corrupted.split(4)):
                active = x.abs().sum((1, 2, 3)).flatten() > 0
                states = []
                for data in (x, noisy):
                    model(data.to(device), mode, states)
                clean, damaged = states
                diff = (damaged-clean).reshape(len(active), -1).norm(dim=1)
                norm = clean.reshape(len(active), -1).norm(dim=1).clamp_min(1e-8)
                distances.extend((diff/norm).cpu()[active].tolist())
            rows.append(dict(condition=cond, full_checkpoint_mode=mode, active_people=len(distances),
                             relative_state_drift=float(np.mean(distances))))
    return rows, val.indices[idx]


@torch.inference_mode()
def predict(models, ds, device, batch, variants, *, seed=SEED, test_classes=None):
    print('Evaluating paired conditions on held-out training samples (no test data).'
          if test_classes is None else f'Evaluating {len(ds)} official test clips, seed {seed}.')
    loader = DataLoader(ds, batch_size=batch, num_workers=2, persistent_workers=True)
    predictions = {}
    for cond in CONDITIONS:
        start = time.monotonic()
        records = {k: [] for k in variants}
        cursor = 0
        for x, labels, ids in loader:
            if not (np.array_equal(ids.numpy(), np.arange(cursor, cursor + len(x)))
                    and np.array_equal(ds.label[ids.numpy()], labels.numpy())):
                raise RuntimeError('Validation sample order changed.')
            cursor += len(x)
            if test_classes and cursor % (batch * 250) == 0:
                print(f'  {cond}: {cursor}/{len(ds)}')
            noisy = perturb(x, ds.indices[ids.numpy()], cond, seed=seed).to(device)
            for key, (arm, mode) in variants.items():
                logits = models[arm](median_filter(noisy) if key == 'median' else noisy, mode)
                if test_classes and logits.shape != (len(x), test_classes):
                    raise ValueError(f'Unexpected output shape for {key}: {logits.shape}')
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f'Nonfinite logits for {key}/{cond}.')
                records[key].append(logits.argmax(1).cpu())
        for key, chunks in records.items():
            predictions[f'{cond}_{key}'] = torch.cat(chunks).numpy()
        names = (tuple(variants) if 'motion_only' in variants else
                 ('baseline', 'median', 'feature_trained', 'features', 'full')
                 if 'feature_trained' in variants else ('baseline', 'median', 'full')
                 if 'baseline' in variants else tuple(variants))
        acc = {key: 100*(predictions[f'{cond}_{key}'] == ds.label).mean() for key in names}
        msg = ', '.join(f'{key} {value:.3f}%' for key, value in acc.items())
        if 'motion_only' in acc:
            msg += f", single vs feature {acc['single_trained']-acc['feature_trained']:+.3f} pp"
        elif 'baseline' in acc:
            msg += f", delta {acc['full']-acc['baseline']:+.3f} pp"
        print(f'{cond}: {msg} ({time.monotonic()-start:.1f}s)')
    return predictions


@torch.inference_mode()
def evaluate(models, ds, out, device, batch, variants=VARIANTS, modes=('standard', 'write', 'full')):
    predictions = predict(models, ds, device, batch, variants)
    np.savez_compressed(out/'predictions.npz', source=ds.indices, labels=ds.label, **predictions)
    summary, paired = comparisons(predictions, ds.label, variants)
    write_csv(out/'summary.csv', summary)
    write_csv(out/'comparison.csv', paired)
    print('Measuring first-layer hidden-state drift on a fixed validation subset.')
    rows, ids = diagnostics(models['full'], ds, device, modes)
    write_csv(out/'state_drift.csv', rows)
    np.save(out/'drift_source_ids.npy', ids)


def verify(out, ds, settings, variants=VARIANTS, arms=ARMS, modes=('standard', 'write', 'full')):
    with np.load(out/'predictions.npz') as saved:
        if not np.array_equal(saved['source'], ds.indices) or not np.array_equal(saved['labels'], ds.label):
            raise ValueError('Incorrect validation split.')
        for cond in CONDITIONS:
            for key in variants:
                array = saved[f'{cond}_{key}']
                if array.shape != ds.label.shape or not ((array >= 0) & (array < 60)).all():
                    raise ValueError('Invalid prediction array.')
        summary, paired = comparisons(saved, ds.label, variants)
    def read(name):
        with (out/name).open(newline='', encoding='utf8') as f:
            return list(csv.DictReader(f))
    for name, rows in [('summary.csv', summary), ('comparison.csv', paired)]:
        actual = read(name)
        if len(actual) != len(rows) or any(any(a[k] != str(v) for k, v in b.items())
                                           for a, b in zip(actual, rows)):
            raise ValueError(f'Failed to reproduce {name}')
    drift = read('state_drift.csv')
    if len(drift) != 3*len(modes) or any(not math.isfinite(float(row['relative_state_drift'])) for row in drift):
        raise ValueError('Invalid state diagnostics.')
    for arm in arms:
        ckpt = torch.load(out/f'{arm}.pt', map_location='cpu', weights_only=True)
        if (ckpt['epoch'] != len(LR) or ckpt['settings'] != settings or ckpt['arm'] != arm
                or len(read(f'{arm}_epochs.csv')) != len(LR)
                or not all(torch.isfinite(w).all() for w in ckpt['model'].values())):
            raise ValueError(f'Invalid {arm} weights or log.')
    files = ['summary.csv', 'comparison.csv', 'state_drift.csv', 'drift_source_ids.npy',
             'predictions.npz', 'settings.json']
    for arm in arms:
        files.extend([f'{arm}.pt', f'{arm}_epochs.csv'])
    return {name: digest(out/name) for name in files}


def run(args):
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This pilot requires a BF16-capable GPU.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if args.shutdown:
        check_shutdown_command(SHUTDOWN)
    print(f'{torch.cuda.get_device_name(device)}: checking CUDA Mamba and gradients.')
    with torch.cuda.device(device):
        preflight(device, args.batch)
    gc.collect()
    torch.cuda.empty_cache()
    if args.smoke_only:
        return
    out = args.out
    print('Checking data and split. Initial hashing of the archive can take a minute.')
    settings = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                    text=True).strip(), dataset='NTU60 X-Sub development/validation',
                    data_sha256=digest(args.data, show_progress=True), batch=args.batch,
                    train_seed=TRAIN_SEED, noise_seed=SEED, lr=list(LR), epochs=len(LR),
                    optimizer='AdamW', weight_decay=.01, frames=64, conditions=CONDITIONS,
                    precision='BF16 training, FP32 validation', variants={k:list(v) for k,v in VARIANTS.items()})
    if (out/'settings.json').exists():
        if json.loads((out/'settings.json').read_text()) != settings:
            raise RuntimeError('Different experiment exists. Use a fresh --out.')
    elif any(out.iterdir()):
        raise RuntimeError('Unexpected output files. Use a fresh --out.')
    write_json(out/'settings.json', settings)
    train, val = split_data(args.data)
    print(f'Clean development {len(train)}, validation {len(val)}.')
    models = {arm: fit(arm, train, settings, out, device) for arm in ARMS}
    del train
    evaluate(models, val, out, device, args.batch)
    hashes = verify(out, val, settings)
    write_json(out/'verified.json', dict(sha256=hashes, validation_samples=len(val)))
    print(f'Both runs verified: {out}')
    if args.shutdown:
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--batch', type=int, choices=(16, 32), default=32)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--shutdown', action='store_true')
    flags.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint ASU pilot is running.')
        if (args.out/'verified.json').exists() and not args.smoke_only:
            parser.error('Already completed. No training or shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
