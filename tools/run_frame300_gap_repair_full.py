"""Evaluate the full six-level NTU60 table with frozen interpolation and repair models."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, InterpolatedFrames, frame_features
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import (
    DEFAULT_OUT, json_write, load_completed_evaluation, load_evaluation, load_evaluation_model,
)
from tools.run_frame300_gap_repair_replication import RUN_ROOT, interpolated_logits, load_repairs
from tools.run_frame300_interpolation_write import load_parallel_source
from tools.run_frame_occlusion import summarize, write_csv


MODELS = ('ctrgcn_zero', 'ctrgcn_interp', 'parallel_mamba_zero', 'parallel_mamba_interp',
          'mamba_repair_forward', 'mamba_repair_bidirectional')
MASK_SEED = MASK_SEEDS[0]


class ComparisonFrames(InterpolatedFrames):
    def __getitem__(self, index):
        filled, target, _, distances = super().__getitem__(index)
        if self.count:
            zero = frame_features(self.feeder.raw_sample(index), self.starts[index], self.count,
                                  mask_all_copies=True)
        else:
            zero = filled
        return zero, filled, target, distances


def compare(pure, mamba, repairs, dataset, config, device):
    # Each item carries two 300-frame inputs. Avoid a second large shared-memory queue.
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False, pin_memory=True)
    hits = torch.zeros(len(MODELS), dtype=torch.long, device=device)
    eligible = torch.zeros((), dtype=torch.long, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    total = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, (zero, filled, target, distances) in enumerate(loader, 1):
            zero, target = (tensor.to(device, non_blocking=True) for tensor in (zero, target))
            pure_zero = pure(zero).float()
            mamba_zero = mamba(zero)
            if dataset.count:
                filled, distances = (tensor.to(device, non_blocking=True) for tensor in (filled, distances))
                pure_interp = pure(filled).float()
                mamba_interp, forward, bidirectional = interpolated_logits(mamba, repairs, filled, distances)
                eligible += distances.gt(0).any(dim=(1, 2)).sum()
            else:
                pure_interp = pure_zero
                mamba_interp = forward = bidirectional = mamba_zero
            logits = torch.stack((pure_zero, pure_interp, mamba_zero, mamba_interp, forward, bidirectional))
            finite &= torch.isfinite(logits).all()
            hits += (logits.argmax(dim=2) == target).sum(dim=1)
            total += len(target)
            if step % 150 == 0 or step == len(loader):
                print(f'  Evaluated {total}/{len(dataset)} samples.', flush=True)
    if not finite.item() or total != len(dataset):
        raise RuntimeError('Incomplete evaluation or non-finite predictions.')
    return dict(samples=total, repaired_samples=eligible.item(),
                **{model: 100 * count / total for model, count in zip(MODELS, hits.tolist())})


def run(args):
    config, receipt, saved, weights = load_parallel_source(args)
    pure_args = SimpleNamespace(out=args.run.parent / 'ctrgcn', data=args.data, device=args.device, batch_size=None)
    pure_config, pure_receipt, pure_saved, pure_weights = load_completed_evaluation(
        pure_args, data_sha256=receipt['data_sha256'])
    shared_keys = config.keys() - {'model', 'model_args', 'work_dir'}
    parallel_args = {key: val for key, val in config['model_args'].items() if key != 'use_reliability'}
    if (pure_config['model'] != 'model.ctrgcn.Model' or pure_receipt['epoch'] != receipt['epoch']
            or pure_config['model_args'] != parallel_args
            or any(config[key] != pure_config[key] for key in shared_keys)
            or pure_saved['mask_policy'] != 'all_copies' or pure_saved['mask_seeds'] != [MASK_SEED]
            or pure_saved['scores']['model'] != 'ctrgcn'):
        raise ValueError('Expected the matched eight-epoch pure CTR-GCN from the same suite.')
    window_hash = digest(args.windows)
    if any(report['source_windows_sha256'] != window_hash for report in (saved, pure_saved)):
        raise ValueError('The six-level window file differs from the source used by the eight-epoch suite.')

    mamba, feeder, device = load_evaluation(config, weights)
    pure, _ = load_evaluation_model(pure_config, pure_weights)
    repairs, repair_receipts = load_repairs(args.run.parent, mamba, receipt, saved)
    rows = []
    with np.load(args.windows, allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], feeder.sample_name)
        for frames in FRAME_COUNTS:
            starts = windows[f'frames_{frames}_seed_{MASK_SEED}']
            dataset = ComparisonFrames(feeder, starts, frames, include_distances=True)
            print(f'Evaluating {frames} masked frames on {len(feeder)} samples.', flush=True)
            row = dict(frames=frames, mask_seed=MASK_SEED if frames else '',
                       **compare(pure, mamba, repairs, dataset, config, device))
            row['forward_vs_same_interp_pp'] = row['mamba_repair_forward'] - row['parallel_mamba_interp']
            row['forward_vs_pure_interp_pp'] = row['mamba_repair_forward'] - row['ctrgcn_interp']
            rows.append(row)
            print(f'  CTR-GCN + interp {row["ctrgcn_interp"]:.3f}%, Mamba + interp '
                  f'{row["parallel_mamba_interp"]:.3f}%, forward {row["mamba_repair_forward"]:.3f}%, '
                  f'bidirectional {row["mamba_repair_bidirectional"]:.3f}%.', flush=True)
    by_model, _ = summarize([dict(model=model, train_seed=config['seed'], frames=row['frames'], top1=row[model])
                             for model in MODELS for row in rows], FRAME_COUNTS)
    summary = {row['model']: row for row in by_model}
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.gap-repair-full-') as temp:
        report = Path(temp)
        write_csv(report / 'summary.csv', [summary[model] for model in MODELS])
        write_csv(report / 'comparison.csv', rows)
        shutil.copyfile(args.windows, report / 'windows.npz')
        json_write(report / 'metadata.json', dict(
            git_commit=revision, mask_seed=MASK_SEED, frame_counts=FRAME_COUNTS, mask_policy='all_copies',
            checkpoints=dict(ctrgcn=pure_receipt, parallel_mamba=receipt), repair_receipts=repair_receipts,
            source_windows_sha256=window_hash,
            artifacts={name: digest(report / name) for name in ('summary.csv', 'comparison.csv', 'windows.npz')}))
        report.rename(args.out)
    for model in MODELS:
        print(f'{model}: occluded mean {summary[model]["occluded_mean"]:.3f}%.', flush=True)
    print(f'Saved full table: {args.out / "summary.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--run', type=Path, default=RUN_ROOT / 'parallel_mamba')
    parser.add_argument('--windows', type=Path, default=DEFAULT_OUT.parent / 'ctrgcn_frame300_clean24'
                        / 'results' / 'windows.npz')
    parser.add_argument('--out', type=Path, default=RUN_ROOT / 'gap_repair_full_seed2026')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.run = args.run.resolve(strict=True)
    args.windows = args.windows.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
