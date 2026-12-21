"""Run both VSM evaluations, matched scan comparisons, and the NTU60 stream probe."""

import argparse
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair, branch_inputs, classify_branch, token_fraction
from model.ctrgcn_multiscale_evidence import MultiscaleEvidence
from tools import run_frame300_multiscale as ms
from tools import run_frame300_paper_controls as pc
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, json_write
from tools.run_frame300_parallel15 import checked_test
from tools.run_frame300_parallel30 import experiments, read_csv
from tools.run_frame300_visible_evidence import TestEvidence
from tools.run_frame_occlusion import write_csv


def verified_files(folder, files):
    result = {}
    for name in files:
        path = folder / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing experiment output: {path}')
        result[str(path.relative_to(ROOT))] = digest(path)
    return result


def verify_multiscale(job, version, seed, continuation_seed=1):
    root = job.out / version
    folder = root / f'seed{seed}'
    meta = pc.read(folder / 'metadata.json')
    pc.check_hash(root / 'weights.pt', meta['training']['sha256'])
    if meta['training'] != pc.read(root / 'completed.json') or meta['mask_seed'] != seed:
        raise ValueError(f'Wrong training or mask receipt: {folder}')
    for name in ('summary.csv', 'comparison.csv'):
        pc.check_hash(folder / name, meta['artifacts'][name])
    counts = ms.FRAME_COUNTS if seed == ms.SEED else ms.FRAME_COUNTS[1:]
    rows = read_csv(folder / 'comparison.csv')
    expected = [*ms.MODELS, ms.NEW] + ([ms.UPGRADE] if version.startswith('multiscale_v2') else [])
    table = read_csv(folder / 'summary.csv')
    if ([int(r['frames']) for r in rows] != list(counts)
            or any(int(r['samples']) != job.split_sizes['test'] for r in rows)
            or [r['model'] for r in table] != expected
            or meta['training']['settings']['seed'] != continuation_seed):
        raise ValueError(f'Incomplete multiscale results: {folder}')
    for row in table:
        values = [float(row[f'frames_{d}']) for d in ms.FRAME_COUNTS[1:]]
        if (not all(0 <= value <= 100 for value in values)
                or not math.isclose(mean(values), float(row['occluded_mean']))):
            raise ValueError(f'Invalid occluded mean: {folder}')
    files = verified_files(folder, ('metadata.json', 'summary.csv', 'comparison.csv'))
    files.update(verified_files(root, ('weights.pt', 'completed.json')))
    return files


def child(script, device, *options):
    subprocess.run([sys.executable, '-u', str(ROOT / 'tools' / script), '--device', str(device), *options],
                   cwd=ROOT, check=True)


@torch.inference_mode()
def compare_direction(frozen, forward, extra, dataset, config, device):
    model, bidirectional, visible = frozen
    loader = DataLoader(dataset, batch_size=config['test_batch_size'],
                        num_workers=config['num_worker'], shuffle=False, pin_memory=True)
    hits = torch.zeros(6, dtype=torch.long, device=device)
    total = 0
    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, batch in enumerate(loader, 1):
            data, target, repaired, observed, gate = (x.to(device, non_blocking=True) for x in batch)
            base, tokens, original = branch_inputs(model, data)
            weight = token_fraction(repaired, tokens)
            scores = [classify_branch(model, base, branch(tokens, original, weight), data.shape[-1])
                      for branch in (forward, bidirectional)]
            delta = gate[:, None] * (visible(data, observed).float() + extra(data, observed).float())
            output = torch.stack([*scores, *(score + delta for score in scores)])
            if not torch.isfinite(output).all():
                raise RuntimeError('Nonfinite scan comparison')
            correct = output.argmax(-1) == target
            a, b = correct[-2:]
            hits += torch.cat((correct.sum(1), (~a & b).sum()[None], (a & ~b).sum()[None]))
            total += len(target)
            if step % 300 == 0:
                print(f'  {total}/{len(dataset)}', flush=True)
    if total != len(dataset):
        raise ValueError('Incomplete direction evaluation')
    single, dual, single_full, dual_full, fixed, broken = hits.tolist()
    if dual_full - single_full != fixed - broken or (not dataset.count and (fixed or broken)):
        raise ValueError('Inconsistent direction comparison')
    return dict(samples=total, forward_gfc=100 * single / total, bidirectional_gfc=100 * dual / total,
                forward_full=100 * single_full / total, bidirectional_full=100 * dual_full / total,
                bidirectional_vs_forward_pp=100 * (fixed - broken) / total, fixed=fixed, broken=broken)


def direction(job):
    out = job.out / 'vsm_v2_scan_direction'
    root = job.out / 'multiscale_v2'
    control = pc.destination(job)
    reference = pc.read(control / 'verified.json')['sha256']
    for name in ('forward.pt', 'settings.json'):
        pc.check_hash(control / name, reference[name])
    saved = pc.read(root / 'completed.json')
    pc.check_hash(root / 'weights.pt', saved['sha256'])
    settings = dict(vsm_v2_sha256=saved['sha256'], control=reference['forward.pt'],
                    windows_sha256=digest(job.out / 'windows.npz'),
                    suite_sha256=digest(job.out / 'suite.json'))
    if pc.read(control / 'settings.json')['source']['suite_sha256'] != settings['suite_sha256']:
        raise ValueError('Forward checkpoint uses a different backbone')
    out.mkdir(exist_ok=True)
    path = out / 'settings.json'
    if path.exists() and pc.read(path) != settings:
        raise ValueError(f'Source files changed: {out}')
    json_write(path, settings)
    anchor = {int(row['frames']): float(row['new_top1'])
              for row in read_csv(root / f'seed{ms.SEED}' / 'comparison.csv')}
    config, frozen, device, _ = ms.load_source(job)
    model = frozen[0]
    forward = pc.load_weights(BidirectionalGapRepair(model.temporal_branch, use_reverse=False),
                              control / 'forward.pt')
    extra = pc.load_weights(MultiscaleEvidence(model.num_class).to(device), root / 'weights.pt')
    test, windows = checked_test(config, job.out / 'windows.npz', test_samples=job.split_sizes['test'])
    rows = []
    for count in ms.FRAME_COUNTS:
        file = out / f'frames_{count}.json'
        if file.exists():
            row = pc.read(file)
        else:
            print(f'{job.split_name}: matched scan comparison, {count} frames.', flush=True)
            dataset = TestEvidence(test, windows[count], count, mask_all_copies=True)
            row = dict(frames=count, **compare_direction(frozen, forward, extra, dataset, config, device))
            json_write(file, row)
        if (row['frames'] != count or row['samples'] != len(test)
                or not abs(row['bidirectional_full'] - anchor[count]) <= 0.10):
            raise ValueError(f'Direction evaluation failed to replay the final VSM: {file}')
        rows.append(row)
    write_csv(out / 'comparison.csv', rows)
    summary = []
    for key in ('forward_gfc', 'bidirectional_gfc', 'forward_full', 'bidirectional_full'):
        summary.append(dict(model=key, **{f"frames_{r['frames']}": r[key] for r in rows},
                            occluded_mean=mean(r[key] for r in rows[1:])))
    write_csv(out / 'summary.csv', summary)
    return verified_files(out, ('settings.json', 'comparison.csv', 'summary.csv'))


def stream(device, job):
    # Separate directory from the earlier exploratory run and leave its files available.
    out = job.out.with_name('frame300_stream_probe_suite')
    files = ('accuracy.csv', 'latency.csv', 'predictions.npz', 'settings.json')
    if out.exists() and not all((out / f).is_file() and (out / f).stat().st_size for f in files):
        out.rename(out.with_name(f'{out.name}_incomplete_{time.time_ns()}'))
    if not out.exists():
        child('run_frame300_stream_probe.py', device, '--samples', '1024', '--out', str(out))
    accuracy = read_csv(out / 'accuracy.csv')
    latency = read_csv(out / 'latency.csv')
    if (len(accuracy) != 40 or len(latency) != 8 or any(int(r['samples']) < 1 for r in accuracy)
            or any(not 0 < float(r['p95_ms']) for r in latency)):
        raise ValueError(f'Incomplete stream results: {out}')
    with np.load(out / 'predictions.npz', allow_pickle=False) as z:
        if z['predictions'].shape != (10, len(z['labels']), 4):
            raise ValueError(f'Incomplete stream predictions: {out}')
    return verified_files(out, files)


def run(device, shutdown):
    jobs = list(experiments(device))
    work = ROOT / 'work_dir'
    result = work / 'frame300_vsm_suite_verified.json'
    if result.exists():
        for path, expected in pc.read(result)['sha256'].items():
            pc.check_hash(ROOT / path, expected)
        print(f'Both splits and stream probe already verified: {result}', flush=True)
        return
    if shutdown:
        check_shutdown_command(SHUTDOWN)
    if not torch.cuda.is_available():
        raise RuntimeError('Start AutoDL in GPU mode')
    torch.cuda.set_device(device)
    if any(not (pc.destination(job) / name).is_file() for job in jobs
           for name in ('forward.pt', 'verified.json', 'settings.json')):
        raise FileNotFoundError('The archived one-direction Mamba controls are required for both NTU splits.')
    files = {}
    for job in jobs:
        split_args = () if job.ntu120_xset else ('--ntu60',)
        if not (job.out / 'multiscale_v1' / f'seed{ms.SEED}' / 'metadata.json').is_file():
            child('run_frame300_multiscale.py', device, *split_args)
        files.update(verify_multiscale(job, 'multiscale_v1', ms.SEED))
        if not (job.out / 'multiscale_v2' / f'seed{ms.SEED}' / 'metadata.json').is_file():
            child('run_frame300_multiscale.py', device, *split_args, '--upgrade')
        files.update(verify_multiscale(job, 'multiscale_v2', ms.SEED))
        if any(not (job.out / 'multiscale_v2' / f'seed{seed}' / 'metadata.json').is_file()
               for seed in ms.MASK_SEEDS[1:]):
            child('run_frame300_multiscale.py', device, *split_args, '--upgrade', '--replicate')
        for seed in ms.MASK_SEEDS[1:]:
            files.update(verify_multiscale(job, 'multiscale_v2', seed))
        for seed in (2, 3):
            root = ms.upgrade_folder(job, seed)
            if not (root / f'seed{ms.SEED}' / 'metadata.json').is_file():
                child('run_frame300_multiscale.py', device, *split_args, '--upgrade',
                      '--continuation-seed', str(seed))
            files.update(verify_multiscale(job, root.name, ms.SEED, continuation_seed=seed))
        files.update(direction(job))
        torch.cuda.empty_cache()
    files.update(stream(device, jobs[0]))
    for path, expected in files.items():
        pc.check_hash(ROOT / path, expected)
    json_write(result, dict(sha256=files))
    print(f'Both splits and stream probe verified: {result}', flush=True)
    if shutdown:
        os.sync()
        print('All requested results saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    import fcntl
    with (ROOT / 'work_dir' / 'frame300_vsm_suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.device, args.shutdown)


if __name__ == '__main__':
    main()
