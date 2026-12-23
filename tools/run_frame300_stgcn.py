"""ST-GCN or AGCN-J under the archived frame300_parallel30 protocol."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import (SHUTDOWN, evaluate, json_write, load_evaluation_model,
                                         smoke, train, verify_all_copies_report)
from tools.run_frame300_parallel15 import backbone_config, checked_test, interp_scores
from tools.run_frame300_parallel30 import experiments
from tools.run_frame_occlusion import summarize, write_csv

NAME = 'frame300_stgcn30'
OUTPUTS = {'stgcn': NAME, 'agcn_j': 'frame300_agcn_j30'}


def configuration(job, variant='stgcn'):
    config = backbone_config(job, 'ctrgcn')
    config['work_dir'] = str(job.out.parent / OUTPUTS[variant] / 'train')
    if variant == 'agcn_j':
        config['model'] = 'model.agcn_joint.Model'
    else:
        config.update(model='model.st_gcn_joint.Model',
                      model_args=dict(num_class=config['model_args']['num_class'], in_channels=9, dropout=0.5))
    return config


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_source(job):
    print(f'Checking {job.split_name} archive and windows.', flush=True)
    suite = read(job.out / 'suite.json')
    window_hash = digest(job.out / 'windows.npz')
    if (suite['split'] != job.split_name or suite['mask_policy'] != 'all_copies'
            or suite['mask_seed'] != MASK_SEEDS[0] or tuple(suite['frame_counts']) != FRAME_COUNTS
            or suite['source_windows_sha256'] != window_hash or suite['artifacts']['windows.npz'] != window_hash):
        raise ValueError(f'Wrong protocol or changed windows: {job.out}')
    data_hash = digest(job.data, show_progress=True)
    for variant in ('ctrgcn', 'parallel_mamba'):
        saved = suite['backbones'][variant]
        launch = job.out / variant / 'train' / 'launch.yaml'
        actual = yaml.safe_load(launch.read_text(encoding='utf-8'))
        actual['device'] = [job.device]
        if (saved['epoch'] != 30 or saved['samples'] != job.split_sizes['test']
                or saved['source_windows_sha256'] != window_hash or saved['data_sha256'] != data_hash
                or digest(launch) != saved['launch_config_sha256'] or actual != backbone_config(job, variant)):
            raise ValueError(f'Inconsistent data or training configuration: {launch}')
    return dict(data_sha256=data_hash, source_windows_sha256=window_hash,
                suite_sha256=digest(job.out / 'suite.json'), split=job.split_name)


def run_split(job, source, revision, variant='stgcn'):
    config = configuration(job, variant)
    zero, interpolated = variant + '_zero', variant + '_interp'
    out = Path(config['work_dir']).parent
    out.mkdir(exist_ok=True)
    windows = job.out / 'windows.npz'
    n = job.split_sizes['test']
    print(f"{job.split_name} {variant}: 30 clean epochs, batch 32, steps 18/26.", flush=True)
    receipt = train(config, source['data_sha256'], revision, preset=variant, run_smoke=False)
    report = out / 'results'
    if digest(windows) != source['source_windows_sha256']:
        raise ValueError('Original test windows changed during training')
    if not report.exists():
        evaluate(config, receipt, report, preset=variant, model_name=zero,
                 mask_all_copies=True, reference_windows=windows, frame_counts=FRAME_COUNTS,
                 test_samples=n, split_name=job.split_name)
    meta = verify_all_copies_report(report, receipt)
    if (meta['samples'] != n or meta['split'] != job.split_name + ' test'
            or meta['source_windows_sha256'] != source['source_windows_sha256']
            or meta['scores']['model'] != zero):
        raise ValueError('Invalid zero-fill evaluation')
    verified = out / 'verified.json'
    if verified.exists():
        record = read(verified)
        if (record['source'] != source or record['training'] != receipt
                or any(digest(out / f) != sha for f, sha in record['sha256'].items())):
            raise ValueError(f'Changed {variant} result: {verified}')
        print(f'Already verified: {out}', flush=True)
        return
    test, starts = checked_test(config, windows, test_samples=n)
    model, device = load_evaluation_model(config, receipt['checkpoint'])
    scores = meta['scores']
    interp = interp_scores(model, test, starts, config, device, scores['frames_0'], variant)
    rows = []
    for count in FRAME_COUNTS:
        for name, value in [(zero, scores[f'frames_{count}']), (interpolated, interp[str(count)])]:
            if not 0 <= value <= 100:
                raise ValueError('Invalid Top-1')
            rows.append(dict(model=name, train_seed=config['seed'], frames=count,
                             mask_seed=MASK_SEEDS[0] if count else '', top1=value))
    summary, _ = summarize(rows, FRAME_COUNTS)
    write_csv(out / 'per_mask.csv', rows)
    write_csv(out / 'summary.csv', summary)
    json_write(verified, dict(training=receipt, source=source, mask_policy='all_copies',
                              parameters=sum(p.numel() for p in model.parameters()), samples=n,
                              sha256={f: digest(out / f) for f in ('summary.csv', 'per_mask.csv')}))
    print((out / 'summary.csv').read_text(encoding='utf-8'), flush=True)
    print(f'Finished {job.split_name}: {out}', flush=True)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=tuple(OUTPUTS), default='stgcn')
    parser.add_argument('--dataset', choices=['both', 'ntu60', 'ntu120'], default='both')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    jobs = [j for j in experiments(args.device)
            if args.dataset in ('both', 'ntu120' if j.ntu120_xset else 'ntu60')]
    with (ROOT / 'work_dir' / (OUTPUTS[args.model] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.shutdown and not args.check_only:
            check_shutdown_command(SHUTDOWN)
        torch.cuda.set_device(args.device)
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        sources = []
        for job in jobs:
            sources.append(check_source(job))
            smoke(configuration(job, args.model))
            torch.cuda.empty_cache()
        if args.check_only:
            return
        for job, source in zip(jobs, sources):
            run_split(job, source, revision, args.model)
            torch.cuda.empty_cache()
        if args.shutdown:
            os.sync()
            request_shutdown(SHUTDOWN)


if __name__ == '__main__':
    main()
