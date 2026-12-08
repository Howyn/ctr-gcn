"""Re-evaluate saved forward and bidirectional Mamba repairs on unseen mask windows."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import InterpolatedFrames, MASK_SEEDS, window_starts
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair, branch_inputs, classify_branch, token_fraction
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import DEFAULT_OUT, json_write, load_evaluation
from tools.run_frame300_interpolation_write import load_parallel_source
from tools.run_frame300_gap_repair import REPAIR_EPOCHS
from tools.run_frame_occlusion import write_csv


COUNTS = (30, 50)
RUN_ROOT = DEFAULT_OUT.parent / 'frame300_parallel8'
REPAIR_DIRS = {'forward': 'gap_repair_forward', 'bidirectional': 'gap_repair'}
MATCHED_KEYS = ('train_seed', 'optimizer', 'learning_rate', 'weight_decay', 'train_frame_counts', 'mask_policy')


def load_repairs(run_root, model, checkpoint, saved):
    repairs, receipts = {}, {}
    for direction, name in REPAIR_DIRS.items():
        path = run_root / name
        metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        weights = path / 'repair.pt'
        if (metadata.get('direction', 'bidirectional') != direction or metadata['checkpoint'] != checkpoint
                or metadata['repair_epochs'] != REPAIR_EPOCHS or metadata['mask_seed'] != MASK_SEEDS[0]
                or metadata['source_windows_sha256'] != saved['artifacts']['windows.npz']
                or digest(weights) != metadata['repair_sha256']):
            raise ValueError(f'Repair weights or source metadata do not match: {path}')
        repair = BidirectionalGapRepair(model.temporal_branch, use_reverse=direction == 'bidirectional')
        repair.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        repairs[direction] = repair.eval()
        receipts[direction] = metadata
    if any(receipts['forward'][key] != receipts['bidirectional'][key] for key in MATCHED_KEYS):
        raise ValueError('The two repair checkpoints used different training settings.')
    return repairs, receipts


def interpolated_logits(model, repairs, data, distances):
    backbone, tokens, original = branch_inputs(model, data)
    gap_weight = token_fraction(distances > 0, tokens)
    features = [original, *(repairs[direction](tokens, original, gap_weight) for direction in REPAIR_DIRS)]
    return torch.stack([classify_branch(model, backbone, item, data.shape[-1]) for item in features])


def compare(model, repairs, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        num_workers=config['num_worker'], pin_memory=True)
    counts = torch.zeros(6, dtype=torch.long, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    total = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, (data, target, _, distances) in enumerate(loader, 1):
            data, target, distances = (x.to(device, non_blocking=True) for x in (data, target, distances))
            logits = interpolated_logits(model, repairs, data, distances)
            finite &= torch.isfinite(logits).all()
            plain, forward, bidirectional = logits.argmax(dim=2) == target
            counts += torch.stack((plain.sum(), forward.sum(), bidirectional.sum(),
                                   (~forward & bidirectional).sum(), (forward & ~bidirectional).sum(),
                                   distances.gt(0).any(dim=(1, 2)).sum()))
            total += len(target)
            if step % 150 == 0 or step == len(loader):
                print(f'  Evaluated {total}/{len(dataset)} samples.', flush=True)
    if not finite.item() or total != len(dataset):
        raise RuntimeError('Non-finite predictions or incomplete evaluation.')
    plain, forward, bidirectional, fixed, broken, eligible = counts.tolist()
    return dict(samples=total, repaired_samples=eligible, interp_top1=100 * plain / total,
                forward_top1=100 * forward / total, bidirectional_top1=100 * bidirectional / total,
                forward_vs_interp_pp=100 * (forward - plain) / total,
                bidirectional_vs_interp_pp=100 * (bidirectional - plain) / total,
                bidirectional_vs_forward_pp=100 * (fixed - broken) / total,
                bidirectional_fixes_forward=fixed, bidirectional_breaks_forward=broken)


def run(args):
    config, checkpoint, saved, weights = load_parallel_source(args)
    model, feeder, device = load_evaluation(config, weights)
    repairs, receipts = load_repairs(args.run.parent, model, checkpoint, saved)
    windows, rows = {}, []
    for count in COUNTS:
        print(f'Evaluating {count} masked frames with new window seed {args.seed}.', flush=True)
        starts = window_starts(len(feeder), count, args.seed)
        windows[f'frames_{count}_seed_{args.seed}'] = starts
        dataset = InterpolatedFrames(feeder, starts, count, include_distances=True)
        row = dict(frames=count, mask_seed=args.seed, **compare(model, repairs, dataset, config, device))
        rows.append(row)
        print(f'  Interpolation {row["interp_top1"]:.3f}%, forward {row["forward_top1"]:.3f}%, '
              f'bidirectional {row["bidirectional_top1"]:.3f}%, '
              f'bidirectional minus forward {row["bidirectional_vs_forward_pp"]:+.3f} pp.', flush=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.gap-repair-replication-') as temp:
        report = Path(temp)
        write_csv(report / 'comparison.csv', rows)
        np.savez_compressed(report / 'windows.npz', samples=feeder.sample_name, **windows)
        json_write(report / 'metadata.json', dict(
            git_commit=revision, mask_seed=args.seed, frame_counts=COUNTS, mask_policy='all_copies',
            repair_receipts=receipts,
            artifacts={name: digest(report / name) for name in ('comparison.csv', 'windows.npz')}))
        report.rename(args.out)
    print(f'Saved results: {args.out / "comparison.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--run', type=Path, default=RUN_ROOT / 'parallel_mamba')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed', type=int, choices=MASK_SEEDS[1:], default=MASK_SEEDS[1])
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.run = args.run.resolve(strict=True)
    args.out = (args.out or RUN_ROOT / f'gap_repair_replication_seed{args.seed}').resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
