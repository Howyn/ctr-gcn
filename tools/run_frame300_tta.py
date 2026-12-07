"""Compare single-view and three-view inference on the frozen NTU60 experiments."""

import argparse
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, OccludedFrames
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import (CLEAN24_OUT, DEFAULT_OUT, evaluate_top1, json_write,
                                         load_completed_evaluation, load_evaluation, verify_all_copies_report)
from tools.run_frame_occlusion import write_csv


ANGLES = (0, -5, 5)
RUNS = (
    ('ctrgcn_mamba_frame300', CLEAN24_OUT, 'results_all_copies'),
    ('reliable-readout-local-24', DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_reliable_readout_local_24'), 'results'),
)


def rotate_y(data, angle):
    """Rotate XYZ, relative XYZ, and displacement together about camera Y."""
    radians = math.radians(angle)
    cosine, sine = math.cos(radians), math.sin(radians)
    x, y, z = data.unflatten(1, (3, 3)).unbind(2)
    return torch.stack((cosine * x + sine * z, y, cosine * z - sine * x), dim=2).flatten(1, 2)


class ThreeView(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data):
        logits = self.model(data).float()
        for angle in ANGLES[1:]:
            logits = logits + self.model(rotate_y(data, angle)).float()
        return logits / len(ANGLES)


def run(args):
    seed = MASK_SEEDS[0]
    rows, reports = [], {}
    expected_windows = None
    for name, path, saved_report in RUNS:
        spec = SimpleNamespace(out=path, data=args.data, device=args.device, batch_size=None)
        config, receipt, _, checkpoint = load_completed_evaluation(spec)
        report = path / saved_report
        metadata = verify_all_copies_report(report, receipt)
        if (receipt['epoch'] != 24 or config['num_epoch'] != 24 or config['model_args']['in_channels'] != 9
                or metadata['scores']['model'] != name):
            raise ValueError(f'Expected the frozen 24-epoch result for {name} in {report}')
        source_windows = report / 'windows.npz'
        with np.load(source_windows, allow_pickle=False) as archive:
            windows = {key: archive[key] for key in archive.files}
        if expected_windows is None:
            expected_windows = windows
        else:
            if set(windows) != set(expected_windows):
                raise ValueError(f'Unexpected sample/window keys in {source_windows}')
            for key in windows:
                np.testing.assert_array_equal(windows[key], expected_windows[key], err_msg=f'Window mismatch: {key}')
        reports[name] = (config, receipt, metadata, checkpoint)

    for name, (config, _, metadata, checkpoint) in reports.items():
        model, feeder, device = load_evaluation(config, checkpoint)
        np.testing.assert_array_equal(expected_windows['samples'], feeder.sample_name)
        predictor = ThreeView(model).eval()
        print(f'Evaluating {name} on {len(feeder)} samples.', flush=True)
        occluded = []
        for count in FRAME_COUNTS:
            key = f'frames_{count}'
            dataset = OccludedFrames(feeder, expected_windows[f'{key}_seed_{seed}'], count,
                                     mask_all_copies=count > 0)
            saved = metadata['scores'][key]
            top1 = evaluate_top1(predictor, dataset, config, device)
            rows.append(dict(model=name, frames=count, single_view_top1=saved, tta_top1=top1, delta_pp=top1 - saved))
            if count:
                occluded.append(top1)
            print(f'  {count} frames: {saved:.3f}% -> {top1:.3f}% ({top1 - saved:+.3f} pp)', flush=True)
        saved_mean = metadata['scores']['occluded_mean']
        mean = float(np.mean(occluded))
        rows.append(dict(model=name, frames='occluded_mean', single_view_top1=saved_mean,
                         tta_top1=mean, delta_pp=mean - saved_mean))
        print(f'  Occluded mean: {saved_mean:.3f}% -> {mean:.3f}% ({mean - saved_mean:+.3f} pp)', flush=True)
        del predictor, model, feeder, dataset

    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.frame300-tta-') as temporary:
        report = Path(temporary)
        write_csv(report / 'comparison.csv', rows)
        json_write(report / 'metadata.json', dict(
            angles_degrees=ANGLES, rotation_axis='camera_y', aggregation='mean_logits', frame_counts=FRAME_COUNTS,
            mask_seed=seed, mask_policy='all_copies',
            checkpoints={name: receipt for name, (_, receipt, _, _) in reports.items()},
            source_windows_sha256={name: metadata['artifacts']['windows.npz']
                                   for name, (_, _, metadata, _) in reports.items()},
            evaluation_script_sha256=digest(Path(__file__)),
            comparison_sha256=digest(report / 'comparison.csv')))
        report.rename(args.out)
    print(f'Saved results: {args.out / "comparison.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT.parent / 'frame300_tta24')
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
