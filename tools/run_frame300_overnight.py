"""Run frame300 jobs sequentially and shut down only after verifying every selected job."""

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown

SHUTDOWN = Path('/usr/bin/shutdown')
SPLITS = {'ntu60': 'ntu60/xsub', 'ntu120': 'ntu120/xset'}
FOLDERS = {'mvsa': 'frame300_parallel30/frame300_mvsa_budget',
           'stgcn': 'frame300_stgcn30', 'agcn_j': 'frame300_agcn_j30'}
FIELDS = [f'frames_{n}' for n in range(0, 51, 10)]


def log(message):
    print(f'[{datetime.now():%F %T}] {message}', flush=True)


def verify(folder, model):
    record = json.loads((folder / 'verified.json').read_text(encoding='utf-8'))
    detail = 'comparison.csv' if model == 'mvsa' else 'per_mask.csv'
    for name in ('summary.csv', detail):
        if digest(folder / name) != record['sha256'][name]:
            raise ValueError(f'Changed file: {folder / name}')
    with (folder / 'summary.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = ['mrc', 'single', 'mvsa'] if model == 'mvsa' else [model + '_zero', model + '_interp']
    if sorted(row['model'] for row in rows) != sorted(expected):
        raise ValueError(f'Unexpected model list in {folder}')
    for row in rows:
        scores = [float(row[key]) for key in FIELDS]
        if (not all(0 <= score <= 100 for score in scores)
                or not math.isclose(sum(scores[1:]) / 5, float(row['occluded_mean']), abs_tol=1e-6)):
            raise ValueError(f'Invalid scores in {folder}')
    return rows


def run(device, shutdown, *, compact=False, finish_only=False):
    if shutdown:
        check_shutdown_command(SHUTDOWN)
    started = time.monotonic()
    failures, results = [], []
    jobs = [(model, ds) for model in FOLDERS for ds in SPLITS
            if not compact or model == 'mvsa' or ds == 'ntu60']
    for index, (model, ds) in enumerate([] if finish_only else jobs, 1):
        folder = ROOT / 'work_dir' / SPLITS[ds] / FOLDERS[model]
        script = 'run_frame300_mvsa_budget.py' if model == 'mvsa' else 'run_frame300_stgcn.py'
        cmd = [sys.executable, '-u', str(ROOT / 'tools' / script), '--dataset', ds, '--device', str(device)]
        if model != 'mvsa':
            cmd.extend(['--model', model])
        label = f'{index}/{len(jobs)} {model} {ds}'
        log(f'START {label}')
        begin = time.monotonic()
        try:
            subprocess.run(cmd, cwd=ROOT, check=True)
            verify(folder, model)
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError) as exc:
            log(f'FAILED {label}: {exc}')
            failures.append(label)
            continue
        log(f'VERIFIED {label} in {(time.monotonic()-begin)/60:.1f} min')
    if failures:
        raise RuntimeError(f'No shutdown. Failed tasks: {failures}')
    for model, ds in jobs:
        folder = ROOT / 'work_dir' / SPLITS[ds] / FOLDERS[model]
        results.extend(dict(split=SPLITS[ds], **r) for r in verify(folder, model))
        log(f'Checked {folder}')
    filename = 'frame300_overnight_compact.csv' if compact else 'frame300_overnight.csv'
    path = ROOT / 'work_dir' / filename
    with path.with_suffix('.tmp').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, ['split', 'model', 'train_seed', *FIELDS, 'occluded_mean'],
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    path.with_suffix('.tmp').replace(path)
    log(f'ALL VERIFIED. Saved {path}')
    if not finish_only:
        log(f'Queue elapsed: {(time.monotonic()-started)/3600:.2f} hours')
    if shutdown:
        log('Requesting AutoDL shutdown.')
        os.sync()
        request_shutdown(SHUTDOWN)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    parser.add_argument('--finish-only', action='store_true',
                        help='Wait for the running queue, then verify and merge saved outputs without training')
    parser.add_argument('--compact', action='store_true',
                        help='Run MVSA on both datasets and ST-GCN/AGCN-J on NTU60 only')
    args = parser.parse_args()
    with (ROOT / 'work_dir' / 'frame300_overnight.lock').open('a') as lock:
        if args.finish_only:
            log('Waiting for the overnight queue lock. No training will be launched.')
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.device, args.shutdown, compact=args.compact, finish_only=args.finish_only)


if __name__ == '__main__':
    main()
