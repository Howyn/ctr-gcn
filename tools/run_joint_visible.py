"""NTU60 held-out pilot: replay A, train A+B once, intervene on the scan order."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_visible import Model, observed, tree_order
from tools import run_joint_asu_evidence as study
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown

pilot, v2 = study.pilot, study.v2
OUT = pilot.OUT.with_name('joint_visible_pilot8')
PARTS = dict(clean=[], left_arm=[5, 6, 7, 8, 22, 23], right_arm=[9, 10, 11, 12, 24, 25],
             hands=[8, 12, 22, 23, 24, 25], legs=list(range(13, 21)), torso=[1, 2, 21])
MODES = ('standard', 'fixed', 'visible')


def hide(x, part):
    if part == 'clean':
        return x
    y = x.clone()
    y[:, :, :, [i - 1 for i in PARTS[part]], :] = 0
    return y


def preflight(device, batch):
    pilot.preflight(device, batch, Model, ('visible',))
    model = Model().to(device).eval()
    x = torch.randn(3, 3, 64, 25, 2, device=device)
    x[0, :, :, :, 1] = 0
    x[1] = 0
    with torch.no_grad():
        torch.testing.assert_close(model(x, 'fixed'), model(x), atol=1e-5, rtol=1e-5)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = model(hide(x, 'torso')).float().square().mean()
    loss.backward()
    for name, p in model.spatial_mamba.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.count_nonzero():
            raise RuntimeError(f'Bad spatial Mamba gradient: {name}')
    print('Spatial scan backward, empty actors and fully observed equivalence passed.')


@torch.inference_mode()
def speed(model, x, mode):
    for _ in range(3):
        model(x, mode)
    torch.cuda.synchronize(x.device)
    start = time.perf_counter()
    for _ in range(10):
        model(x, mode)
    torch.cuda.synchronize(x.device)
    return dict(mode=mode, batch=len(x),
                parameters=sum(p.numel() for name, p in model.named_parameters()
                               if not name.startswith('consistency.')),
                clean_clips_per_second=10 * len(x) / (time.perf_counter() - start))


@torch.inference_mode()
def evaluate(model, modes, val, device, batch, *, benchmark=True, classes=60):
    records = {mode: [] for mode in modes}
    missing = np.zeros(25, dtype=np.int64)
    people = 0
    bench = []
    cursor = 0
    for x, labels, ids in DataLoader(val, batch_size=batch, shuffle=False):
        if not (np.array_equal(ids.numpy(), np.arange(cursor, cursor + len(x)))
                and np.array_equal(val.label[ids.numpy()], labels.numpy())):
            raise RuntimeError('Validation order changed.')
        x = x.to(device)
        if benchmark and not cursor:
            bench = [speed(model, x, mode) for mode in modes]
        seen = observed(x)
        active = seen.any(dim=1, keepdim=True)
        people += int(active.sum())
        missing += (active & ~seen).sum(0).cpu().numpy()
        for mode in modes:
            outputs = []
            for part in PARTS:
                logits = model(hide(x, part), mode)
                if logits.shape != (len(x), classes) or not torch.isfinite(logits).all():
                    raise ValueError(f'Invalid logits: {mode}/{part}')
                outputs.append(logits.argmax(1))
            records[mode].append(torch.stack(outputs, dim=0).cpu().numpy())
        cursor += len(x)
        if cursor % (batch * (40 if len(val) < 5000 else 200)) == 0 or cursor == len(val):
            print(f'  {modes}: {cursor}/{len(val)} clips across all six conditions')
    if cursor != len(val) or not people:
        raise ValueError('Invalid validation sample coverage.')
    audit = dict(active_people=people, clean_all_zero_by_joint_1_based=missing.tolist(),
                 joint_2_all_zero=int(missing[1]))
    return {m: np.concatenate(rows, axis=1) for m, rows in records.items()}, audit, bench


def report(predictions, labels):
    # Average five conditions within each clip before paired bootstrap.
    hits = np.stack([predictions[m] == labels for m in MODES]).astype(float)
    if hits.shape != (3, len(PARTS), len(labels)):
        raise ValueError('Prediction dimensions changed.')
    hits = np.concatenate([hits, hits[:, 1:].mean(1, keepdims=True)], axis=1)
    scores = 100 * hits.mean(-1)
    ci = study.bootstrap(hits[2:] - hits[:2])
    summary, paired = [], []
    for j, part in enumerate([*PARTS, 'part_mean']):
        a, fixed, visible = scores[:, j]
        summary.append(dict(condition=part, baseline_top1=a, fixed_top1=fixed, visible_top1=visible,
                            vs_baseline_pp=visible-a, vs_fixed_pp=visible-fixed))
        for k, control in enumerate(MODES[:2]):
            delta, lo, hi = ci[k, j]
            paired.append(dict(condition=part, contrast='visible_vs_'+control,
                               delta_pp=delta, lower95_pp=lo, upper95_pp=hi))
    checks = dict(clean_loss_at_most_1pp=bool(scores[2, 0] >= scores[0, 0] - 1.),
                  both_means_higher=bool((ci[:, -1, 0] > 0).all()),
                  both_lower_bounds_positive=bool((ci[:, -1, 1] > 0).all()),
                  multiple_parts_each=bool(((ci[:, 1:-1, 0] > 0).sum(1) >= 2).all()))
    return summary, paired, checks


def verify_training(model, settings, out, arm='visible'):
    saved = torch.load(out/f'{arm}.pt', map_location='cpu', weights_only=True)
    if (saved['arm'] != arm or saved['epoch'] != len(pilot.LR)
            or saved['settings'] != settings):
        raise ValueError('Training receipt mismatch.')
    for key, val in model.state_dict().items():
        if not torch.equal(val.cpu(), saved['model'][key]):
            raise ValueError(f'Checkpoint mismatch: {key}')
    with (out/f'{arm}_epochs.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if ([int(row['epoch']) for row in rows] != list(range(1, len(pilot.LR)+1))
            or [float(row['lr']) for row in rows] != list(pilot.LR)):
        raise ValueError('Training history mismatch.')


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
    print('Checking NTU60 and the original 8-epoch development baseline.')
    cfg, proof = v2.source_info(pilot.OUT, digest(args.data, show_progress=True), standard_only=True)
    batch = cfg['batch']
    out = OUT
    settings = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                    text=True).strip(),
                    source=cfg, standard_sha256=proof['sha256']['standard.pt'], batch=batch,
                    train_seed=pilot.TRAIN_SEED, lr=list(pilot.LR), bootstrap=study.REPEATS,
                    order_1_based=(tree_order()+1).tolist(), parts=PARTS, train_occlusion=False)
    path = out/'settings.json'
    if any(out.iterdir()) and (not path.is_file() or json.loads(path.read_text()) != settings):
        raise ValueError('Output directory has incompatible artifacts.')
    preflight(device, batch)
    train, val = pilot.split_data(args.data)
    if (len(val) != proof['validation_samples'] or np.intersect1d(train.indices, val.indices).size
            or len(train)+len(val) != 40091):
        raise ValueError('Pilot split mismatch.')
    with np.load(pilot.OUT/'predictions.npz') as old:
        if not (np.array_equal(val.indices, old['source']) and np.array_equal(val.label, old['labels'])):
            raise ValueError('Holdout clips differ from the baseline.')
        old_clean = old['clean_baseline']
    pilot.write_json(path, settings)
    base = v2.restore(pilot.OUT, cfg, 'standard', device)
    pred, audit, bench = evaluate(base, ('standard',), val, device, batch)
    del base
    changes = int((old_clean != pred['standard'][0]).sum())
    if old_clean.shape != val.label.shape or changes > .01*len(val):
        raise ValueError('Baseline clean prediction replay discrepancy > 1%.')
    print('Clean visibility audit:', audit)
    print('A replay, Top-1 (%):', dict(zip(PARTS, (100*(pred['standard'] == val.label).mean(1)).round(3).tolist())))
    print('Training A + visible spatial Mamba, one arm only.')
    model = pilot.fit('visible', train, settings, out, device, Model)
    verify_training(model, settings, out)
    new, replay, costs = evaluate(model, ('fixed', 'visible'), val, device, batch)
    if replay != audit:
        raise ValueError('Clean visibility audit differs across runs.')
    pred.update(new)
    summary, paired, checks = report(pred, val.label)
    arrays = dict(source=val.indices, labels=val.label, conditions=np.array(list(PARTS)), **pred)
    np.savez_compressed(out/'predictions.npz', **arrays)
    with np.load(out/'predictions.npz') as saved:
        if any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
            raise ValueError('Prediction readback failed.')
    hashes = {name: digest(out/name) for name in
              ('settings.json', 'visible.pt', 'visible_epochs.csv', 'predictions.npz')}
    for name, rows in [('summary.csv', summary), ('paired.csv', paired), ('cost.csv', bench + costs)]:
        hashes[name] = study.v3.save_checked(out/name, rows)
    receipt = dict(sha256=hashes, validation_samples=len(val), clean_baseline_changes=changes,
                   visibility=audit, checks=checks, screening_passed=all(checks.values()))
    pilot.write_json(out/'verified.json', receipt)
    if json.loads((out/'verified.json').read_text()) != receipt:
        raise ValueError('Receipt readback failed.')
    print((out/'summary.csv').read_text())
    print(f'Results verified. Screening passed: {all(checks.values())}. See {out}')
    if args.shutdown:
        os.sync()
        print('Requesting AutoDL shutdown.')
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is active.')
        if (OUT/'verified.json').exists():
            parser.error('Already complete. See summary.csv.')
        run(args)


if __name__ == '__main__':
    main()
