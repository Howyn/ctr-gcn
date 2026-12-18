"""Complete the clean-training 2x2 study for V4's independently trained single-lag arm."""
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

from model.joint_asu_v4 import Model, MotionOnly
from tools import run_joint_asu_v4 as v4
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown

pilot, v2, v3 = v4.pilot, v4.v2, v4.v3
OUT = pilot.OUT.with_name('joint_asu_single_evidence8')
SEEDS = (2026, 2027, 2028)
REPEATS = 2000
# Keep the names from V4. In particular 'single' in its prediction archive
# was an intervention on the *multi*-lag model and must never be used here.
VARIANTS = {k: v4.VARIANTS[k] for k in ('baseline', 'feature_trained', 'single_trained',
                                       'xyz', 'median', 'full')}
VARIANTS['motion_only'] = ('motion_only', 'motion_only')
NAMES = {'baseline': 'baseline', 'feature_trained': 'feature_only',
         'motion_only': 'motion_only', 'single_trained': 'combined',
         'xyz': 'xyz', 'median': 'median', 'full': 'multiscale'}
GROUPS = {c: [c] for c in pilot.CONDITIONS}
for family in ('gauss', 'shift'):
    GROUPS[family + '_mean'] = [c for c in pilot.CONDITIONS if c.startswith(family + '_')]


def load_v4(path, cfg, receipt, control_hashes, device):
    proof = json.loads((path/'verified.json').read_text())
    files = ('settings.json', 'single.pt', 'full.pt', 'predictions.npz', 'drift_source_ids.npy')
    hashes = {k: digest(path/k) for k in files}
    if (any(proof['sha256'][k] != v for k, v in hashes.items())
            or proof['validation_samples'] != receipt['validation_samples']):
        raise ValueError('Unexpected V4 files or validation count.')
    settings = json.loads((path/'settings.json').read_text())
    expected = dict(cfg, commit='bb05f4336508b19e341ea05524fbe03063e9282c',
                    v1_sha256=receipt['sha256'], v3_sha256=control_hashes,
                    variants={k:list(v) for k, v in v4.VARIANTS.items()},
                    algorithm='joint_motion_v4', lags={'single':[1,1,1], 'full':[1,2,4]},
                    trained_arms=list(v4.ARMS), primary='gauss_mean', contrasts=list(v4.CONTRASTS))
    if settings != expected:
        raise ValueError('V4 configuration mismatch.')
    models = {}
    for arm in v4.ARMS:
        ck = torch.load(path/f'{arm}.pt', weights_only=True, map_location='cpu')
        if ck['arm'] != arm or ck['epoch'] != len(pilot.LR) or ck['settings'] != settings:
            raise ValueError(f'Invalid V4 {arm} checkpoint.')
        model = Model()
        model.load_state_dict(ck['model'], strict=True)
        models[arm] = model.to(device).eval()
    return models, hashes


def correct(pred, labels, keys, *, classes=60):
    """One indicator per clip. Never resample noise levels or seeds as new clips."""
    result = {}
    for k in keys:
        hits = {}
        for c in pilot.CONDITIONS:
            a = pred[f'{c}_{k}']
            if (a.shape != labels.shape or a.dtype.kind not in 'iu'
                    or not ((a >= 0) & (a < classes)).all()):
                raise ValueError(f'Invalid predictions for {c}/{k}.')
            hits[c] = (a == labels)
        result[NAMES[k]] = np.stack([np.mean([hits[c] for c in group], axis=0)
                                    for group in GROUPS.values()])
    return result


def bootstrap(values, repeats=REPEATS):
    """Paired percentile intervals in percentage points, last axis = clip."""
    rng = np.random.default_rng(2026)
    n = values.shape[-1]
    boot = []
    for start in range(0, repeats, 100):
        ids = rng.integers(n, size=(min(100, repeats-start), n))
        weights = np.stack([np.bincount(row, minlength=n) for row in ids])
        boot.append(weights @ values.reshape(-1, n).T / n)
    bounds = np.percentile(np.concatenate(boot), (2.5, 97.5), axis=0)
    return 100 * np.stack((values.mean(-1), *bounds.reshape(2, *values.shape[:-1])), axis=-1)


def report(hits, source):
    combined, feature = hits['combined'], hits['feature_only']
    gain = combined - feature
    contrasts = {'motion_after_feature': gain,
                 'gain_adjusted_for_clean': gain - gain[list(GROUPS).index('clean')],
                 'combined_vs_xyz': combined - hits['xyz'],
                 'combined_vs_base': combined - hits['baseline'],
                 'feature_vs_base': feature - hits['baseline']}
    if 'multiscale' in hits:
        contrasts['single_vs_multi'] = combined - hits['multiscale']
    elif 'median' in hits:
        contrasts['combined_vs_median'] = combined - hits['median']
    if 'motion_only' in hits:
        alone = hits['motion_only'] - hits['baseline']
        contrasts.update(motion_vs_base=alone, feature_after_motion=combined-hits['motion_only'],
                         interaction=gain-alone)
    stats = bootstrap(np.stack(list(contrasts.values())))
    summary, intervals = [], []
    for i, condition in enumerate(GROUPS):
        head = dict(noise_seed=source, condition=condition)
        row = dict(head, **{k: round(100*float(v[i].mean()), 5) for k, v in hits.items()})
        for j, contrast in enumerate(contrasts):
            avg, low, high = (round(float(x), 5) for x in stats[j,i])
            intervals.append(dict(head, contrast=contrast, delta_pp=avg, lo95=low, hi95=high))
            if j == 0:
                row.update(motion_after_feature_pp=avg, lo95=low, hi95=high)
        summary.append(row)
        if condition == 'gauss_mean':
            print(f"{source}: combined {row['combined']:.3f}%, vs feature-only "
                  f"{row['motion_after_feature_pp']:+.3f} pp [{row['lo95']:+.3f}, {row['hi95']:+.3f}]")
    return summary, intervals


def archive_check(path, val):
    with np.load(path/'predictions.npz') as pred:
        if (not np.array_equal(pred['source'], val.indices)
                or not np.array_equal(pred['labels'], val.label)):
            raise ValueError('V4 held-out clips or order changed.')
        return correct(pred, val.label, [k for k in NAMES if k != 'motion_only'])


def state_drift(models, val, path, device):
    # Reuse identical clips and active-person selection for independent checkpoints.
    def capture(x, key, trace):
        arm, mode = VARIANTS[key]
        return models[arm](x, mode, trace)
    modes = ('baseline', 'feature_trained', 'motion_only', 'single_trained', 'full')
    rows, ids = pilot.diagnostics(capture, val, device, modes,
                                  conditions=('gauss_05', 'gauss_10', 'shift_40', 'rotate_arm'))
    if not np.array_equal(ids, np.load(path/'drift_source_ids.npy')):
        raise ValueError('V4 diagnostic clips changed.')
    for row in rows:
        row['checkpoint'] = NAMES[row.pop('full_checkpoint_mode')]
        if row['active_people'] <= 0 or not np.isfinite(row['relative_state_drift']):
            raise ValueError('Invalid state diagnostics.')
    return rows, ids


def evaluate(models, val, device, batch, source, out):
    all_hits, summary, intervals, hashes = {}, [], [], {}
    for seed in SEEDS:
        print(f'Noise seed {seed}: paired validation on {len(val)} clips.')
        pred = pilot.predict(models, val, device, batch, VARIANTS, seed=seed)
        if seed == SEEDS[0]:
            replay = v3.replay_check(source, pred, val, {k:k for k in NAMES if k != 'motion_only'})
            print(f'V4 replay: max changed predictions per condition {max(replay.values())}.')
        name = f'predictions_{seed}.npz'
        np.savez_compressed(out/name, labels=val.label, source=val.indices, **pred)
        with np.load(out/name) as saved:
            if (not np.array_equal(saved['labels'], val.label)
                    or not np.array_equal(saved['source'], val.indices)
                    or any(not np.array_equal(saved[k], v) for k, v in pred.items())):
                raise RuntimeError('Prediction archive mismatch.')
            all_hits[seed] = correct(saved, val.label, NAMES)
        hashes[name] = digest(out/name)
        s, p = report(all_hits[seed], seed)
        summary.extend(s)
        intervals.extend(p)
    # Exploratory seed 2026 is excluded from this replication average.
    pooled = {k: np.mean([all_hits[s][k] for s in SEEDS[1:]], axis=0) for k in NAMES.values()}
    s, p = report(pooled, 'new_seeds_mean')
    summary.extend(s)
    intervals.extend(p)
    for file, rows in [('summary.csv', summary), ('paired.csv', intervals),
                       ('primary.csv', [r for r in summary if r['condition'] == 'gauss_mean'])]:
        hashes[file] = v3.save_checked(out/file, rows)
    return hashes, replay


def run(args):
    out = args.out
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 support required.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if args.shutdown:
        check_shutdown_command(pilot.SHUTDOWN)
    print('Checking data, V1, V3, and both independent V4 checkpoints.')
    cfg, receipt = v2.source_info(args.v1, digest(args.data, show_progress=True))
    feature, ctrl = v4.feature_control(args.v3, cfg, receipt, device)
    models, prev = load_v4(args.v4, cfg, receipt, ctrl, device)
    models.update(control=feature, standard=v2.restore(args.v1, cfg, 'standard', device))
    settings = dict(cfg, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                    cwd=ROOT, text=True).strip(), v1_sha256=receipt['sha256'], v3_sha256=ctrl,
                    v4_sha256=prev, algorithm='single_motion_factorial', trained_arms=['motion_only'],
                    variants={k:list(v) for k,v in VARIANTS.items()}, names=NAMES,
                    seeds=list(SEEDS), bootstrap=REPEATS, primary='gauss_mean')
    if (out/'settings.json').exists():
        if json.loads((out/'settings.json').read_text()) != settings:
            raise ValueError('Incompatible experiment directory. Use a new --out.')
    elif any(out.iterdir()):
        raise ValueError('Nonempty output without settings.')
    train, val = pilot.split_data(args.data)
    if len(val) != receipt['validation_samples']:
        raise ValueError('Validation size changed.')
    print(f'Clean training {len(train)}, held-out validation {len(val)}.')
    _, paired = report(archive_check(args.v4, val), 'archived_2026')
    pilot.write_json(out/'settings.json', settings)
    hashes = {'archived_paired.csv': v3.save_checked(out/'archived_paired.csv', paired)}
    print('Checking motion-only Mamba equivalence and gradients.')
    pilot.preflight(device, cfg['batch'], MotionOnly, ('motion_only',))
    gc.collect()
    torch.cuda.empty_cache()
    models['motion_only'] = pilot.fit('motion_only', train, settings, out, device, MotionOnly)
    del train
    ck = torch.load(out/'motion_only.pt', map_location='cpu', weights_only=True)
    with (out/'motion_only_epochs.csv').open(newline='') as stream:
        epochs = list(csv.DictReader(stream))
    if (ck['settings'] != settings or ck['arm'] != 'motion_only' or ck['epoch'] != len(pilot.LR)
            or [int(r['epoch']) for r in epochs] != list(range(1, len(pilot.LR)+1))
            or not all(torch.isfinite(t).all() for t in ck['model'].values())):
        raise RuntimeError('Invalid motion-only checkpoint or training log.')
    models['motion_only'].load_state_dict(ck['model'], strict=True)
    print('Comparing first-layer states on the V4 diagnostic subset.')
    drift, ids = state_drift(models, val, args.v4, device)
    np.save(out/'drift_source_ids.npy', ids)
    hashes.update({k:digest(out/k) for k in ('motion_only.pt', 'motion_only_epochs.csv',
                                              'drift_source_ids.npy', 'settings.json')})
    hashes['state_drift.csv'] = v3.save_checked(out/'state_drift.csv', drift)
    results, replay = evaluate(models, val, device, cfg['batch'], args.v4, out)
    hashes.update(results)
    if any(digest(out/k) != h for k, h in hashes.items()):
        raise RuntimeError('Output changed during verification.')
    pilot.write_json(out/'verified.json', dict(sha256=hashes, validation_samples=len(val),
                                               replay_changed_predictions=replay))
    print(f'All checks passed. See {out}/primary.csv and {out}/paired.csv')
    if args.shutdown:
        print('Verified results saved. Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--v1', type=Path, default=pilot.OUT)
    parser.add_argument('--v3', type=Path, default=v3.OUT)
    parser.add_argument('--v4', type=Path, default=v4.OUT)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint pilot is running.')
        if (args.out/'verified.json').exists():
            parser.error('Already verified. No training or shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
