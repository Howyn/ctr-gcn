"""Run both 30-epoch paper experiments and their paired masking-window replications."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu120_frame300 import SPLIT_SIZES as XSET_SIZES
from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, SPLIT_SIZES, check_archive, json_write, verify_all_copies_report
from tools.run_frame300_parallel15 import (
    BACKBONES, BATCH_SIZE, EXTRA_CHECKPOINTS, FINAL_MODELS, backbone_config, prepare, run_experiment,
)
from tools.run_frame300_visible_evidence import MODELS


def experiments(device):
    for xset, name, sizes, archive, split_dir in (
        (False, 'NTU60 X-Sub', SPLIT_SIZES, 'ntu/NTU60_CS.npz', 'ntu60/xsub'),
        (True, 'NTU120 X-Set', XSET_SIZES, 'ntu120/NTU120_CSub_frame300.npz', 'ntu120/xset'),
    ):
        yield SimpleNamespace(ntu120_xset=xset, split_name=name, split_sizes=sizes, device=device,
                              epochs=30, data=ROOT / 'data' / archive,
                              out=ROOT / 'work_dir' / split_dir / 'frame300_parallel30')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_scores(out, test_size):
    summary = read_csv(out / 'summary.csv')
    comparison = read_csv(out / 'comparison.csv')
    replication = out / 'visible_evidence_replication'
    extra = read_csv(replication / 'comparison.csv')
    means = read_csv(replication / 'mean_by_seed.csv')
    if ([row['model'] for row in summary] != list(FINAL_MODELS)
            or [int(row['frames']) for row in comparison] != list(FRAME_COUNTS)
            or any(row['mask_seed'] != (str(MASK_SEEDS[0]) if int(row['frames']) else '') for row in comparison)
            or [int(row['mask_seed']) for row in means] != list(MASK_SEEDS)
            or [(int(r['mask_seed']), int(r['frames'])) for r in extra]
            != [(s, n) for s in MASK_SEEDS[1:] for n in FRAME_COUNTS[1:]]):
        raise ValueError(f'Incomplete main table or replication: {out}')

    for row in comparison + extra:
        if int(row['samples']) != test_size:
            raise ValueError(f'Incomplete test split: {out}')
        base, full = (float(row[name]) for name in MODELS)
        gain = 100 * (int(row['fixed']) - int(row['broken'])) / test_size
        if (not 0 <= base <= 100 or not 0 <= full <= 100
                or not math.isclose(full - base, gain, abs_tol=1e-9)
                or not math.isclose(float(row['delta_pp']), gain, abs_tol=1e-9)):
            raise ValueError(f'Invalid paired accuracy: {out}')
    for row in summary:
        values = [float(row[f'frames_{n}']) for n in FRAME_COUNTS]
        if (any(not 0 <= value <= 100 or value != float(pair[row['model']])
                for value, pair in zip(values, comparison))
                or not math.isclose(mean(values[1:]), float(row['occluded_mean']), abs_tol=1e-9)):
            raise ValueError(f'Inconsistent scores for {row["model"]}: {out}')
    for row in means:
        selected = [r for r in comparison + extra if r['mask_seed'] == row['mask_seed']]
        if len(selected) != len(FRAME_COUNTS) - 1:
            raise ValueError(f'Missing mask conditions: {out}')
        for field, name in zip(('base_occluded_mean', 'auxiliary_occluded_mean', 'delta_pp'),
                               (*MODELS, 'delta_pp')):
            if not math.isclose(float(row[field]), mean(float(r[name]) for r in selected), abs_tol=1e-9):
                raise ValueError(f'Inconsistent replication mean: {out}')


def verify_run(job, revision, data_hash, window_hash):
    import yaml

    out = job.out
    replication = out / 'visible_evidence_replication'
    suite = json.loads((out / 'suite.json').read_text(encoding='utf-8'))
    report = json.loads((replication / 'metadata.json').read_text(encoding='utf-8'))
    if (suite['git_commit'] != revision or report['git_commit'] != revision
            or suite['split'] != job.split_name or suite['backbone_epochs'] != 30
            or suite['lr_steps'] != [18, 26] or suite['warm_up_epoch'] != 2
            or suite['batch_size'] != BATCH_SIZE or suite['mask_seed'] != MASK_SEEDS[0]
            or tuple(suite['frame_counts']) != FRAME_COUNTS or tuple(report['frame_counts']) != FRAME_COUNTS[1:]
            or suite['mask_policy'] != 'all_copies' or report['mask_policy'] != 'all_copies'
            or suite['source_windows_sha256'] != window_hash or suite['artifacts']['windows.npz'] != window_hash
            or tuple(report['mask_seeds']) != MASK_SEEDS[1:] or report['source']['windows_sha256'] != window_hash):
        raise ValueError(f'Unexpected run settings: {out}')
    for folder, metadata in ((out, suite), (replication, report)):
        for name, expected in metadata['artifacts'].items():
            if digest(folder / name) != expected:
                raise ValueError(f'Changed result: {folder / name}')
    checkpoints = {}
    for variant in BACKBONES:
        backbone = suite['backbones'][variant]
        train = out / variant / 'train'
        receipt = json.loads((train / 'completed.json').read_text(encoding='utf-8'))
        if (verify_all_copies_report(train.parent / 'results', receipt) != backbone
                or (variant == 'parallel_mamba' and report['source']['backbone'] != receipt)
                or backbone['data_sha256'] != data_hash or backbone['epoch'] != 30
                or backbone['git_commit'] != revision or backbone['source_windows_sha256'] != window_hash
                or yaml.safe_load((train / 'launch.yaml').read_text(encoding='utf-8')) != backbone_config(job, variant)
                or digest(train / 'launch.yaml') != backbone['launch_config_sha256']):
            raise ValueError(f'Incorrect training inputs: {train}')
        for epoch in [*EXTRA_CHECKPOINTS, 30]:
            files = list(train.glob(f'runs-{epoch}-*.pt'))
            if len(files) != 1 or not files[0].stat().st_size:
                raise ValueError(f'Missing or ambiguous epoch {epoch} checkpoint in {train}')
            checksum = digest(files[0])
            if epoch == 30 and checksum != backbone['checkpoint_sha256']:
                raise ValueError(f'Changed final checkpoint: {files[0]}')
            checkpoints[str(files[0].relative_to(out))] = checksum
    if suite['visible_evidence']['settings']['gap_repair_sha256'] != suite['gap_repair']['sha256']:
        raise ValueError(f'Mismatched replication inputs: {out}')
    for branch in ('gap_repair', 'visible_evidence'):
        saved = suite[branch]
        if (report['source'][branch] != saved or digest(out / branch / 'weights.pt') != saved['sha256']
                or saved['settings']['backbone'] != report['source']['backbone']
                or saved['settings']['backbone']['checkpoint_sha256']
                != suite['backbones']['parallel_mamba']['checkpoint_sha256']):
            raise ValueError(f'Mismatched branch weights: {out / branch}')
    verify_scores(out, job.split_sizes['test'])
    return dict(split=job.split_name, checkpoints=checkpoints, suite_sha256=digest(out / 'suite.json'),
                replication_sha256=digest(replication / 'metadata.json'))


def run(device, shutdown):
    if shutdown:
        check_shutdown_command(SHUTDOWN)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    jobs = list(experiments(device))
    for job in jobs:
        if not job.data.is_file():
            raise FileNotFoundError(job.data)
        job.out.mkdir(parents=True, exist_ok=True)
    check_archive(jobs[0].data)
    prepared = [prepare(job) for job in jobs]
    for job, inputs in zip(jobs, prepared):
        if not (job.out / 'visible_evidence_replication/metadata.json').exists():
            print(f'Starting {job.split_name} in {job.out}', flush=True)
            run_experiment(job, revision, *inputs)
        verify_run(job, revision, inputs[0], inputs[2])
        print(f'{job.split_name} results and three mask seeds verified.', flush=True)

    # Recheck both runs immediately before the one shutdown request.
    reports = [verify_run(job, revision, inputs[0], inputs[2]) for job, inputs in zip(jobs, prepared)]
    receipt = ROOT / 'work_dir/frame300_parallel30_completed.json'
    json_write(receipt, dict(git_commit=revision, runs=reports))
    print(f'Both experiments verified: {receipt}', flush=True)
    if shutdown:
        os.sync()
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or args.device < 0:
        parser.error('Use Linux CUDA with a nonnegative device index.')
    import fcntl

    work = ROOT / 'work_dir'
    work.mkdir(exist_ok=True)
    with (work / 'frame300_parallel30.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('The 30-epoch suite is already running.')
        run(args.device, args.shutdown)


if __name__ == '__main__':
    main()
