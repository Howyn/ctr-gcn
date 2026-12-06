"""Replay new continuous-frame windows on the trained plain and reliable readouts."""

import argparse
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import MASK_SEEDS, OccludedFrames, window_starts
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import (DEFAULT_OUT, evaluate_top1, json_write, load_completed_evaluation,
                                         load_evaluation)
from tools.run_frame_occlusion import write_csv


COUNTS = (40, 50)
RUNS = ('segment-readout', 'reliable-readout')


def run(args):
    runs = {}
    shared_config = None
    source_windows_sha256 = None
    for name in RUNS:
        path = DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_' + name.replace('-', '_'))
        spec = SimpleNamespace(out=path, data=args.data, device=args.device, batch_size=None)
        config, receipt, metadata, checkpoint = load_completed_evaluation(spec)
        model_args = config['model_args']
        if (receipt['epoch'] != 18 or metadata['scores']['model'] != name
                or metadata['mask_policy'] != 'all_copies' or metadata['mask_seeds'] != [MASK_SEEDS[0]]
                or config['model'] != 'model.ctrgcn_mamba_segment.Model'
                or model_args['use_reliability'] != (name == 'reliable-readout')
                or model_args['use_local_motion']):
            raise ValueError(f'Expected the original 18-epoch {name} evaluation in {path}.')
        comparable = dict(config, work_dir=None, model_args=dict(model_args, use_reliability=None))
        if shared_config is not None and (comparable != shared_config
                                          or metadata['source_windows_sha256'] != source_windows_sha256):
            raise ValueError('The readouts used different training recipes or different original windows.')
        shared_config = comparable
        source_windows_sha256 = metadata['source_windows_sha256']
        runs[name] = (config, receipt, metadata, checkpoint)

    samples, windows = None, {}
    scores = {}
    for name, (config, _, metadata, checkpoint) in runs.items():
        model, feeder, device = load_evaluation(config, checkpoint)
        if samples is None:
            samples = np.asarray(feeder.sample_name)
            windows = {(count, seed): window_starts(len(feeder), count, seed)
                       for count in COUNTS for seed in MASK_SEEDS[1:]}
        else:
            np.testing.assert_array_equal(samples, feeder.sample_name)
        scores[name] = {(count, MASK_SEEDS[0]): metadata['scores'][f'frames_{count}'] for count in COUNTS}
        for (count, seed), starts in windows.items():
            print(f'Evaluating {name}: {count} frames, mask seed {seed}.', flush=True)
            dataset = OccludedFrames(feeder, starts, count, mask_all_copies=True)
            top1 = evaluate_top1(model, dataset, config, device)
            scores[name][count, seed] = top1
            print(f'  Top-1: {top1:.3f}% ({len(feeder)} samples).', flush=True)
        del model, feeder, dataset

    rows, averages = [], []
    for count in COUNTS:
        for seed in MASK_SEEDS:
            plain, reliable = (scores[name][count, seed] for name in RUNS)
            rows.append(dict(frames=count, mask_seed=seed, source='saved' if seed == MASK_SEEDS[0] else 'replication',
                             plain_top1=plain, reliable_top1=reliable, reliable_minus_plain_pp=reliable - plain))
        plain, reliable = (sum(scores[name][count, seed] for seed in MASK_SEEDS[1:]) / len(MASK_SEEDS[1:])
                           for name in RUNS)
        averages.append(dict(frames=count, plain_mean_top1=plain, reliable_mean_top1=reliable,
                             reliable_minus_plain_pp=reliable - plain))

    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.readout-replication-') as directory:
        report = Path(directory)
        write_csv(report / 'comparison.csv', rows)
        write_csv(report / 'mean_new_seeds.csv', averages)
        np.savez_compressed(report / 'windows.npz', samples=samples,
                            **{f'frames_{count}_seed_{seed}': starts for (count, seed), starts in windows.items()})
        files = ('comparison.csv', 'mean_new_seeds.csv', 'windows.npz')
        json_write(report / 'metadata.json', dict(frames=COUNTS, mask_seeds=MASK_SEEDS[1:], mask_policy='all_copies',
                   original_windows_sha256=source_windows_sha256,
                   readouts={name: receipt for name, (_, receipt, _, _) in runs.items()},
                   artifacts={name: digest(report / name) for name in files}))
        report.rename(args.out)
    print(f'Saved comparison: {args.out / "comparison.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--out', type=Path,
                        default=DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_readout_replication'))
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
