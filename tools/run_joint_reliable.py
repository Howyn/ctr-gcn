"""One fixed XYZ + gated state training per split, paired with formal15 predictions."""
import argparse
import csv
from functools import partial
import gc
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_reliable import Model, reference
from tools import run_joint_asu_formal as base
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown

pilot, study = base.pilot, base.study
NAME = 'joint_reliable_state15'
SOURCE = 'e971e29553aea8f47883a9aabcd030fea8623a0d'
OLD = {'baseline':'baseline', 'xyz':'xyz', 'feature_only':'feature_trained'}
NEW = {k:('reliable', k) for k in ('reliable', 'gate_off')}
CONTROLS = (*OLD, 'gate_off')
save = study.v3.save_checked


def check_kernel(kernel, device):
    """All three actual sequence lengths. Test all six derivatives, including A and gain."""
    pilot.reset()
    for d, length in ((64, 64), (96, 32), (160, 16)):
        def rand(channels):
            return torch.randn(3, channels, length, device=device)
        args = [rand(d), rand(d).sigmoid(), -torch.rand(d, 16, device=device)*16,
                rand(16), rand(16), rand(d).sigmoid()]
        for x in args:
            x.requires_grad_()
        upstream = rand(d)
        expected = reference(*args)
        actual = kernel(*args)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
        for a, b in zip(torch.autograd.grad(actual, args, upstream),
                        torch.autograd.grad(expected, args, upstream)):
            torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-4)


def choose_kernel(device, reference_only):
    if not reference_only:
        try:
            from model.joint_reliable_triton import fused
            check_kernel(fused, device)
        except Exception as exc:
            print(f'Fused scan unavailable or failed parity; using slower PyTorch: {exc}')
        else:
            print('Fused scan values and gradients agree with direct recurrence.')
            return fused
    return reference


def previous(work, split, checksum):
    folder = work/split/base.NAME
    receipt = base.read_json(work/f'{base.NAME}_both.json')
    if (receipt[split] != digest(folder/'verified.json') or
            not base.check_complete(folder, base.configuration(split, SOURCE, checksum))):
        raise ValueError(f'Original data, settings or results changed: {folder}')
    return folder, receipt[split]


def archive(folder, ds, classes):
    with np.load(folder/'predictions.npz') as saved:
        if not np.array_equal(saved['labels'], ds.label) or not np.array_equal(saved['source'], ds.indices):
            raise ValueError('Test identities or labels differ from formal15.')
        hits = study.correct(saved, ds.label, OLD.values(), classes=classes)
    with (folder/'summary.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if [r['condition'] for r in rows] != list(study.GROUPS):
        raise ValueError('Wrong archived conditions.')
    for key in OLD:
        if not np.allclose(hits[key].mean(1)*100, [float(r[key]) for r in rows], rtol=0, atol=1e-5):
            raise ValueError(f'Cannot reproduce archived result for {key}.')
    return hits


def new_hits(pred, ds, classes):
    hits = {}
    for key in NEW:
        conditions = {}
        for c in pilot.CONDITIONS:
            v = pred[f'{c}_{key}']
            if (v.shape != ds.label.shape or v.dtype.kind not in 'iu'
                    or not ((v >= 0) & (v < classes)).all()):
                raise ValueError(f'Invalid {key} predictions at {c}')
            conditions[c] = v == ds.label
        hits[key] = np.stack([np.mean([conditions[c] for c in group], axis=0)
                              for group in study.GROUPS.values()])
    return hits


def report(hits):
    contrasts = {k:hits['reliable'] - hits[k] for k in CONTROLS}
    adjusted = contrasts['xyz'] - contrasts['xyz'][list(study.GROUPS).index('clean')]
    contrasts['xyz_adjusted_for_clean'] = adjusted
    intervals = study.bootstrap(np.stack(list(contrasts.values())))
    summary, paired = [], []
    for i, c in enumerate(study.GROUPS):
        row = dict(condition=c, **{k:round(100*float(v[i].mean()), 5) for k,v in hits.items()})
        for j, k in enumerate(contrasts):
            mean, lo, hi = [round(float(x), 5) for x in intervals[j,i]]
            if not np.isfinite([mean,lo,hi]).all():
                raise ValueError('Nonfinite paired scores.')
            paired.append(dict(condition=c, contrast=f'reliable_vs_{k}', delta_pp=mean,
                               lo95=lo, hi95=hi))
            if k in CONTROLS:
                row[f'vs_{k}_pp'] = mean
        summary.append(row)
        if c in ('clean', 'gauss_mean', 'gauss_10'):
            print(f"{c}: {row['reliable']:.3f}%, vs XYZ {row['vs_xyz_pp']:+.3f} pp, "
                  f"vs same weights gate off {row['vs_gate_off_pp']:+.3f} pp.")
    return summary, paired


def evaluate(model, data, cfg, source, out, device):
    test = base.dataset(data, 'test', cfg['classes'], cfg['test_count'])
    hits = archive(source, test, cfg['classes'])
    models = {'reliable':model}
    pred = pilot.predict(models, test, device, cfg['batch'], NEW, seed=cfg['noise_seed'],
                         test_classes=cfg['classes'])
    path = out/'predictions.npz'
    np.savez_compressed(path, source=test.indices, labels=test.label, **pred)
    with np.load(path) as saved:
        if (not np.array_equal(saved['labels'], test.label) or not np.array_equal(saved['source'], test.indices)
                or any(not np.array_equal(saved[k], v) for k,v in pred.items())):
            raise RuntimeError('Prediction read-back failed.')
        hits.update(new_hits(saved, test, cfg['classes']))
    summary, paired = report(hits)
    hashes = {'predictions.npz': digest(path), 'summary.csv':save(out/'summary.csv', summary),
              'paired.csv':save(out/'paired.csv', paired)}
    sample = torch.stack([torch.as_tensor(test[i][0]) for i in range(cfg['batch'])]).to(device)
    stats = base.profile(models, NEW, sample)
    if any(not np.isfinite(r['clips_per_second']) or r['clips_per_second'] <= 0 for r in stats):
        raise RuntimeError('Invalid speed results.')
    hashes['efficiency.csv'] = save(out/'efficiency.csv', stats)
    drift, ids = pilot.diagnostics(model, test, device, tuple(NEW), conditions=base.DRIFT)
    if not np.array_equal(ids, np.load(source/'drift_source_ids.npy')):
        raise ValueError('Mismatched drift subset.')
    for row in drift:
        row['mode'] = row.pop('full_checkpoint_mode')
        if row['active_people'] <= 0 or not np.isfinite(row['relative_state_drift']):
            raise ValueError('Invalid drift.')
    np.save(out/'drift_source_ids.npy', ids)
    hashes['drift_source_ids.npy'] = digest(out/'drift_source_ids.npy')
    hashes['state_drift.csv'] = save(out/'state_drift.csv', drift)
    return hashes


def verified(out, cfg):
    path = out/'verified.json'
    if not path.exists():
        return False
    hashes = base.read_json(path)['sha256']
    required = {'settings.json', 'reliable.pt', 'reliable_epochs.csv', 'predictions.npz',
                'summary.csv', 'paired.csv', 'efficiency.csv', 'state_drift.csv', 'drift_source_ids.npy'}
    if (set(hashes) != required or base.read_json(out/'settings.json') != cfg or
            any(digest(out/k) != h for k,h in hashes.items())):
        raise ValueError(f'Changed experiment at {out}')
    return True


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
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    kernel = choose_kernel(device, args.reference)
    jobs = []
    for split, (relative, classes, train_n, test_n) in base.SPLITS.items():
        data = args.data_root/relative
        out = args.work_root/split/NAME
        print(f'Checking archived controls for {split}.')
        checksum = digest(data, show_progress=True)
        source, proof = previous(args.work_root, split, checksum)
        cfg = base.configuration(split, revision, checksum)
        cfg.update(algorithm=NAME, source_sha256=proof, controls=OLD, arms=['reliable'],
                   variants={k:list(v) for k,v in NEW.items()}, kernel=kernel.__name__,
                   fixed_xyz_train_and_test=True)
        cls = partial(Model, num_class=classes, kernel=kernel)
        jobs.append((data, cfg, source, out, cls))
        if verified(out, cfg):
            continue
        if out.exists() and any(out.iterdir()) and base.read_json(out/'settings.json') != cfg:
            raise ValueError(f'Incompatible settings at {out}')
        pilot.preflight(device, cfg['batch'], cls, ('reliable',))
        gc.collect()
        torch.cuda.empty_cache()
    if args.smoke_only:
        return
    for data, cfg, source, out, cls in jobs:
        if verified(out, cfg):
            print(f'Already verified: {out}')
            continue
        out.mkdir(parents=True, exist_ok=True)
        pilot.write_json(out/'settings.json', cfg)
        print(f"Training only reliable on {cfg['split']}, kernel {kernel.__name__}.")
        train = base.dataset(data, 'train', cfg['classes'], cfg['train_count'])
        model = pilot.fit('reliable', train, cfg, out, device, cls, resumable=True)
        del train
        gc.collect()
        base.verify_training(out, cfg, 'reliable', model)
        hashes = {k:digest(out/k) for k in ('reliable.pt','reliable_epochs.csv','settings.json')}
        hashes.update(evaluate(model, data, cfg, source, out, device))
        if any(digest(out/k) != h for k,h in hashes.items()):
            raise ValueError('Report verification failed.')
        pilot.write_json(out/'verified.json', dict(sha256=hashes, test_samples=cfg['test_count']))
        print(f"Saved {out}/summary.csv")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    final = {}
    for _, cfg, source, out, _ in jobs:
        if not verified(out, cfg) or digest(source/'verified.json') != cfg['source_sha256']:
            raise RuntimeError('Missing run or changed source.')
        final[cfg['split']] = digest(out/'verified.json')
    pilot.write_json(args.work_root/f'{NAME}_both.json', final)
    print('Both comparisons verified.', final)
    if args.shutdown:
        print('Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--work-root', type=Path, default=ROOT/'work_dir')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--reference', action='store_true')
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--shutdown', action='store_true')
    flags.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    with (args.work_root/'ntu60/xsub/.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is active.')
        if (args.work_root/f'{NAME}_both.json').exists() and not args.smoke_only:
            parser.error('Already complete. No shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
