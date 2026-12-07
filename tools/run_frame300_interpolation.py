"""Evaluate frozen NTU60 checkpoints with linear interpolation of masked frames."""

import argparse
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, InterpolatedFrames
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import (CLEAN24_OUT, DEFAULT_OUT, evaluate_top1, json_write,
                                         load_completed_evaluation, load_evaluation, verify_all_copies_report)
from tools.run_frame_occlusion import summarize, write_csv


RUNS = {
    'ctrgcn': ('ctrgcn-24', DEFAULT_OUT.with_name('ctrgcn_frame300_clean24'), 'results'),
    'mamba': ('ctrgcn_mamba_frame300', CLEAN24_OUT, 'results_all_copies'),
    'plain': ('segment-readout-24', DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_segment_readout_24'), 'results'),
    'reliable': ('reliable-readout-24', DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_reliable_readout_24'), 'results'),
    'full': ('reliable-readout-local-24', DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_reliable_readout_local_24'), 'results'),
}


def run(args):
    seed = MASK_SEEDS[0]
    windows = None
    runs, checkpoints, window_digests = {}, {}, {}
    print(f'Checking the SHA-256 of {args.data} ({args.data.stat().st_size / 1024**3:.2f} GiB).', flush=True)
    data_sha256 = digest(args.data, show_progress=True)
    print('Data checksum computed. Checking the saved models and occlusion windows.', flush=True)
    for selection in dict.fromkeys(args.models):
        name, path, saved_report = RUNS[selection]
        spec = SimpleNamespace(out=path, data=args.data, device=args.device, batch_size=None)
        config, receipt, _, checkpoint = load_completed_evaluation(spec, data_sha256=data_sha256)
        report = path / saved_report
        metadata = verify_all_copies_report(report, receipt)
        if (receipt['epoch'] != 24 or config['num_epoch'] != 24 or config['model_args']['in_channels'] != 9
                or metadata['scores']['model'] != name):
            raise ValueError(f'Expected the frozen 24-epoch result for {name} in {report}')
        with np.load(report / 'windows.npz', allow_pickle=False) as archive:
            saved_windows = {key: archive[key] for key in archive.files}
        if windows is None:
            windows = saved_windows
        else:
            if set(windows) != set(saved_windows):
                raise ValueError(f'Unexpected sample/window keys in {report}')
            for key in windows:
                np.testing.assert_array_equal(saved_windows[key], windows[key], err_msg=f'Window mismatch: {key}')
        runs[name] = (config, checkpoint, metadata['scores'])
        checkpoints[name] = receipt
        window_digests[name] = metadata['artifacts']['windows.npz']

    rows = []
    for name, (config, checkpoint, scores) in runs.items():
        print(f'Loading checkpoint and test data for {name}.', flush=True)
        model, feeder, device = load_evaluation(config, checkpoint)
        np.testing.assert_array_equal(windows['samples'], feeder.sample_name)
        include_observed = config['model_args'].get('use_reliability', False)
        print(f'Evaluating {name} on {len(feeder)} samples.', flush=True)
        for count in FRAME_COUNTS:
            key = f'frames_{count}'
            dataset = InterpolatedFrames(feeder, windows[f'{key}_seed_{seed}'], count,
                                         include_observed=include_observed)
            print(f'  {count} frames:', flush=True)
            top1 = evaluate_top1(model, dataset, config, device, show_progress=True)
            delta = top1 - scores[key]
            print(f'  {count} frames: {top1:.3f}% ({delta:+.3f} pp from the saved result)', flush=True)
            rows.append(dict(model=name, train_seed=config['seed'], frames=count,
                             mask_seed=seed if count else '', top1=top1))
        del model, feeder, dataset

    summary, _ = summarize(rows, FRAME_COUNTS)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.frame300-interpolation-') as temporary:
        report = Path(temporary)
        write_csv(report / 'summary.csv', summary)
        write_csv(report / 'per_mask.csv', rows)
        json_write(report / 'metadata.json', dict(
            interpolation='linear with visible endpoints in the original sequence',
            reliability='observed before interpolation', frame_counts=FRAME_COUNTS, mask_seed=seed,
            mask_policy='all_copies', checkpoints=checkpoints, source_windows_sha256=window_digests,
            artifacts={name: digest(report / name) for name in ('summary.csv', 'per_mask.csv')}))
        report.rename(args.out)
    print(f'Saved results: {args.out / "summary.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--models', nargs='+', choices=RUNS, default=('mamba', 'full'))
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT.parent / 'frame300_interp24')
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
