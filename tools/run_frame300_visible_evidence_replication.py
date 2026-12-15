"""Re-evaluate the saved visible-evidence branch with two new occlusion window seeds."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, window_starts
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import json_write, load_evaluation
from tools.run_frame300_gap_repair_replication import RUN_ROOT, load_repairs
from tools.run_frame300_interpolation_write import load_parallel_source
from tools.run_frame300_visible_evidence import EPOCHS, MODELS, SEED, TestEvidence, evaluate
from tools.run_frame_occlusion import write_csv


COUNTS = FRAME_COUNTS[1:]
NEW_SEEDS = MASK_SEEDS[1:]


def load_auxiliary(path, model, device, receipt, saved, repair_receipt):
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    if (metadata['checkpoint'] != receipt or metadata['bidirectional_repair'] != repair_receipt
            or metadata['auxiliary_epochs'] != EPOCHS or metadata['mask_seed'] != SEED
            or tuple(metadata['frame_counts']) != FRAME_COUNTS or metadata['mask_policy'] != 'all_copies'
            or metadata['source_windows_sha256'] != saved['source_windows_sha256']):
        raise ValueError(f'Auxiliary checkpoint provenance does not match the original run: {path}')
    for name in ('visible_evidence.pt', 'summary.csv', 'comparison.csv'):
        if digest(path / name) != metadata['artifacts'][name]:
            raise ValueError(f'Changed auxiliary artifact: {path / name}')
    auxiliary = VisibleEvidence(model.num_point, model.num_class).to(device).eval()
    auxiliary.load_state_dict(torch.load(path / 'visible_evidence.pt', map_location='cpu', weights_only=True),
                              strict=True)
    with (path / 'summary.csv').open(newline='', encoding='utf-8') as stream:
        saved_means = {row['model']: float(row['occluded_mean']) for row in csv.DictReader(stream)}
    return auxiliary, metadata, saved_means


def mean_row(seed, base, auxiliary):
    return dict(mask_seed=seed, base_occluded_mean=base, auxiliary_occluded_mean=auxiliary,
                delta_pp=auxiliary - base)


def run(args):
    config, receipt, saved, weights = load_parallel_source(args)
    model, test, device = load_evaluation(config, weights)
    repairs, repair_receipts = load_repairs(args.run.parent, model, receipt, saved)
    repair = repairs['bidirectional']
    auxiliary, source_metadata, saved_means = load_auxiliary(
        args.aux_run, model, device, receipt, saved, repair_receipts['bidirectional'])
    replicate(args.out, config, model, repair, auxiliary, test, device, source_metadata, saved_means)


def replicate(out, config, model, repair, auxiliary, test, device, source_metadata, saved_means):
    rows, windows = [], {}
    means = [mean_row(SEED, *(saved_means[name] for name in MODELS))]
    for seed in NEW_SEEDS:
        seed_rows = []
        for frames in COUNTS:
            starts = window_starts(len(test), frames, seed)
            windows[f'frames_{frames}_seed_{seed}'] = starts
            dataset = TestEvidence(test, starts, frames, mask_all_copies=True)
            print(f'Evaluating {frames} frames, fresh window seed {seed}.', flush=True)
            row = dict(frames=frames, mask_seed=seed, **evaluate(model, repair, auxiliary, dataset, config, device))
            seed_rows.append(row)
            print(f'  Main {row[MODELS[0]]:.3f}%, with auxiliary {row[MODELS[1]]:.3f}%, '
                  f'change {row["delta_pp"]:+.3f} pp.', flush=True)
        means.append(mean_row(seed, *(mean(row[name] for row in seed_rows) for name in MODELS)))
        rows.extend(seed_rows)

    frame_means = []
    for frames in COUNTS:
        selected = [row for row in rows if row['frames'] == frames]
        gains = [row['delta_pp'] for row in selected]
        subset_gains = [row['delta_without_interpolation_pp'] for row in selected
                        if row['active_without_interpolation']]
        frame_means.append(dict(frames=frames, **{name: mean(row[name] for row in selected) for name in MODELS},
                                mean_delta_pp=mean(gains), min_delta_pp=min(gains), max_delta_pp=max(gains),
                                mean_delta_without_interpolation_pp=mean(subset_gains) if subset_gains else ''))
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.visible-evidence-replication-') as temp:
        report = Path(temp)
        write_csv(report / 'comparison.csv', rows)
        write_csv(report / 'mean_by_seed.csv', means)
        write_csv(report / 'mean_by_frame.csv', frame_means)
        np.savez_compressed(report / 'windows.npz', samples=test.sample_name, **windows)
        files = ('comparison.csv', 'mean_by_seed.csv', 'mean_by_frame.csv', 'windows.npz')
        json_write(report / 'metadata.json', dict(
            git_commit=revision, source=source_metadata, frame_counts=COUNTS,
            mask_seeds=NEW_SEEDS, mask_policy='all_copies',
            artifacts={name: digest(report / name) for name in files}))
        report.rename(out)
    for row in means:
        print(f'Seed {row["mask_seed"]}: {row["base_occluded_mean"]:.3f}% to '
              f'{row["auxiliary_occluded_mean"]:.3f}% ({row["delta_pp"]:+.3f} pp).', flush=True)
    print(f'Saved stability results: {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--run', type=Path, default=RUN_ROOT / 'parallel_mamba')
    parser.add_argument('--aux-run', type=Path, default=RUN_ROOT / 'visible_evidence_seed2026')
    parser.add_argument('--out', type=Path, default=RUN_ROOT / 'visible_evidence_replication')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.run = args.run.resolve(strict=True)
    args.aux_run = args.aux_run.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
