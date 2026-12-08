"""Train a Mamba gap repair branch on a frozen NTU60 checkpoint."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import (
    FRAME_COUNTS as OCCLUSION_LEVELS, MASK_SEEDS, OCCLUSION_PREFIX, Feeder, InterpolatedFrames,
    frame_features, interpolated_features,
)
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair, branch_inputs, classify_branch, token_fraction
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import DEFAULT_OUT, SPLIT_SIZES, json_write, load_evaluation_model
from tools.run_frame300_interpolation_write import load_parallel_source
from tools.run_frame300_parallel_suite import FRAME_COUNTS
from tools.run_frame_occlusion import write_csv


REPAIR_EPOCHS = 2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01


class RepairTrainingPairs(Dataset):
    def __init__(self, feeder):
        self.feeder = feeder

    def set_epoch(self, seed, epoch):
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        self.counts = rng.choice(OCCLUSION_LEVELS[1:], size=len(self.feeder))
        self.starts = rng.integers(0, OCCLUSION_PREFIX - self.counts + 1)

    def __len__(self):
        return len(self.feeder)

    def __getitem__(self, index):
        raw = self.feeder.raw_sample(index)
        clean = frame_features(raw)
        filled, _, distances = interpolated_features(raw, self.starts[index], self.counts[index],
                                                       include_distances=True)
        return clean, filled, self.feeder.label[index], distances > 0


def train(model, repair, pairs, config, device):
    # The paired 300-frame inputs are large. Load in-process to avoid double shared-memory queues.
    loader = DataLoader(pairs, batch_size=config['batch_size'], shuffle=True, pin_memory=True,
                        generator=torch.Generator().manual_seed(config['seed']))
    optimizer = torch.optim.AdamW(repair.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
    repair.train()
    for epoch in range(1, REPAIR_EPOCHS + 1):
        pairs.set_epoch(config['seed'], epoch)
        print(f'Training repair branch, epoch {epoch}/{REPAIR_EPOCHS}, {len(loader)} batches.', flush=True)
        for step, (clean, filled, target, gap) in enumerate(loader, 1):
            clean, filled, target, gap = (tensor.to(device, non_blocking=True)
                                          for tensor in (clean, filled, target, gap))
            target = target.long()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
                with torch.no_grad():
                    _, _, teacher = branch_inputs(model, clean)
                    backbone_logits, tokens, original = branch_inputs(model, filled)
                    observed = clean[:, :3].ne(0).any(dim=(1, 3)).transpose(1, 2)
                    gap_weight = token_fraction(gap, tokens)
                    target_weight = token_fraction(gap & observed, tokens)
                repaired = repair(tokens, original, gap_weight)
                logits = classify_branch(model, backbone_logits, repaired, filled.shape[-1])
                per_token = F.smooth_l1_loss(repaired.float(), teacher.float(), reduction='none').mean(dim=-1)
                reconstruction = (per_token * target_weight).sum() / target_weight.sum().clamp_min(1)
                loss = F.cross_entropy(logits, target) + reconstruction
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {step}.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 150 == 0 or step == len(loader):
                print(f'  {step}/{len(loader)} batches, loss {loss.item():.4f}, '
                      f'feature loss {reconstruction.item():.4f}', flush=True)
    if not torch.count_nonzero(repair.project.weight).item():
        raise RuntimeError('The repair projection did not receive an effective update.')


def evaluate(model, repair, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        num_workers=config['num_worker'], pin_memory=True)
    counts = torch.zeros(4, dtype=torch.long, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    total = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, (data, target, _, distance) in enumerate(loader, 1):
            data, target, distance = (x.to(device, non_blocking=True) for x in (data, target, distance))
            backbone_logits, tokens, original = branch_inputs(model, data)
            gap_weight = token_fraction(distance > 0, tokens)
            repaired = repair(tokens, original, gap_weight) if dataset.count else original
            ordinary = classify_branch(model, backbone_logits, original, data.shape[-1])
            candidate = classify_branch(model, backbone_logits, repaired, data.shape[-1])
            finite &= torch.isfinite(ordinary).all() & torch.isfinite(candidate).all()
            before, after = ordinary.argmax(1) == target, candidate.argmax(1) == target
            eligible = distance.gt(0).any(dim=(1, 2)).sum()
            counts += torch.stack((before.sum(), (~before & after).sum(), (before & ~after).sum(), eligible))
            total += len(target)
            if step % 150 == 0 or step == len(loader):
                print(f'  Evaluated {total}/{len(dataset)} samples.', flush=True)
    if total != len(dataset) or not finite.item():
        raise RuntimeError('Non-finite logits or incomplete evaluation.')
    correct, fixed, broken, eligible = counts.tolist()
    return dict(samples=total, repaired_samples=eligible, interp_top1=100 * correct / total,
                repair_top1=100 * (correct + fixed - broken) / total, delta_pp=100 * (fixed - broken) / total,
                fixed=fixed, broken=broken)


def run(args):
    config, receipt, saved, checkpoint = load_parallel_source(args)
    torch.manual_seed(config['seed'])
    model, device = load_evaluation_model(config, checkpoint)
    model.requires_grad_(False)
    repair = BidirectionalGapRepair(model.temporal_branch, use_reverse=args.direction == 'bidirectional')
    args.out.mkdir(parents=True, exist_ok=False)
    print(f'Loaded frozen checkpoint: {checkpoint}', flush=True)
    print(f'Repair scan: {args.direction}.', flush=True)
    train_set = Feeder(**dict(config['train_feeder_args'], data_path=str(args.data)))
    if train_set.split != 'train' or len(train_set) != SPLIT_SIZES['train']:
        raise ValueError('Expected the full NTU60 X-Sub training split.')
    train(model, repair, RepairTrainingPairs(train_set), config, device)
    del train_set
    weights = args.out / 'repair.pt'
    torch.save(repair.state_dict(), weights)
    print(f'Saved repair weights: {weights}', flush=True)

    test_set = Feeder(**config['test_feeder_args'])
    if test_set.split != 'test' or len(test_set) != SPLIT_SIZES['test']:
        raise ValueError('Expected the full NTU60 X-Sub test split.')
    repair.eval()
    seed = MASK_SEEDS[0]
    rows = []
    with np.load(args.run / 'results' / 'windows.npz', allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], test_set.sample_name)
        for count in FRAME_COUNTS:
            key = f'frames_{count}'
            print(f'Evaluating {count} masked frames with ordinary interpolation and repair.', flush=True)
            dataset = InterpolatedFrames(test_set, windows[f'{key}_seed_{seed}'], count, include_distances=True)
            row = dict(frames=count, mask_seed=seed if count else '', saved_zero_fill_top1=saved['scores'][key],
                       **evaluate(model, repair, dataset, config, device))
            rows.append(row)
            print(f'  Interpolation {row["interp_top1"]:.3f}%, repair {row["repair_top1"]:.3f}%, '
                  f'change {row["delta_pp"]:+.3f} pp.', flush=True)
    comparison = args.out / 'comparison.csv'
    write_csv(comparison, rows)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    json_write(args.out / 'metadata.json', dict(
        git_commit=revision, checkpoint=receipt, repair_sha256=digest(weights),
        repair_epochs=REPAIR_EPOCHS, direction=args.direction, train_seed=config['seed'], optimizer='AdamW',
        learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        train_frame_counts=OCCLUSION_LEVELS[1:], test_frame_counts=FRAME_COUNTS,
        mask_policy='all_copies', mask_seed=seed, source_windows_sha256=saved['artifacts']['windows.npz'],
        comparison_sha256=digest(comparison)))
    print(f'Saved results: {comparison}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--run', type=Path, default=DEFAULT_OUT.parent / 'frame300_parallel8' / 'parallel_mamba')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--direction', choices=('bidirectional', 'forward'), default='bidirectional',
                        help='Compare a reverse scan with a local-token branch at the same projection width.')
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.run = args.run.resolve(strict=True)
    if args.out is None:
        name = 'gap_repair' if args.direction == 'bidirectional' else 'gap_repair_forward'
        args.out = DEFAULT_OUT.parent / 'frame300_parallel8' / name
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    run(args)


if __name__ == '__main__':
    main()
