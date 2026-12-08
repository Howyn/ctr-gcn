"""Train a visible-evidence classifier on a frozen bidirectional Mamba repair model."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, Feeder, OccludedFrames, visible_evidence_features
from model.ctrgcn_mamba_gap_repair import branch_inputs, classify_branch, token_fraction
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import DEFAULT_OUT, SPLIT_SIZES, json_write, load_evaluation_model
from tools.run_frame300_gap_repair import RepairTrainingPairs
from tools.run_frame300_gap_repair_replication import RUN_ROOT, load_repairs
from tools.run_frame300_interpolation_write import load_parallel_source
from tools.run_frame_occlusion import summarize, write_csv


EPOCHS = 2
LR = 1e-3
WEIGHT_DECAY = 0.01
MODELS = ('bidirectional_repair', 'bidirectional_repair_visible_evidence')
SEED = MASK_SEEDS[0]


def sample(feeder, index, start, count):
    data, repaired, observed, gate = visible_evidence_features(feeder.raw_sample(index), start, count)
    return data, int(feeder.label[index]), repaired, observed, gate


class TrainingEvidence(RepairTrainingPairs):
    def __getitem__(self, index):
        return sample(self.feeder, index, self.starts[index], self.counts[index])


class TestEvidence(OccludedFrames):
    def __getitem__(self, index):
        return sample(self.feeder, index, self.starts[index], self.count)


def repair_logits(model, repair, data, repaired):
    backbone, tokens, original = branch_inputs(model, data)
    features = repair(tokens, original, token_fraction(repaired, tokens))
    return classify_branch(model, backbone, features, data.shape[-1])


def train(model, repair, auxiliary, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, pin_memory=True,
                        num_workers=config['num_worker'], generator=torch.Generator().manual_seed(config['seed']))
    optimizer = torch.optim.AdamW(auxiliary.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
    auxiliary.train()
    for epoch in range(1, EPOCHS + 1):
        dataset.set_epoch(config['seed'], epoch)
        print(f'Training visible evidence, epoch {epoch}/{EPOCHS}, {len(loader)} batches.', flush=True)
        active_samples = torch.zeros((), dtype=torch.long, device=device)
        for step, batch in enumerate(loader, 1):
            data, target, repaired, observed, gate = (item.to(device, non_blocking=True) for item in batch)
            active = gate > 0
            active_samples += active.sum()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
                with torch.no_grad():
                    base = repair_logits(model, repair, data, repaired)
                candidate = base + gate[:, None] * auxiliary(data, observed).float()
                per_sample = F.cross_entropy(candidate, target, reduction='none')
                loss = (per_sample * active).sum() / active.sum().clamp_min(1)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {step}.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 150 == 0 or step == len(loader):
                print(f'  {step}/{len(loader)} batches, loss {loss.item():.4f}', flush=True)
        print(f'  Activated on {active_samples.item()}/{len(dataset)} training samples.', flush=True)
    if not torch.count_nonzero(auxiliary.classifier.weight).item():
        raise RuntimeError('The auxiliary classifier did not receive an effective update.')


def evaluate(model, repair, auxiliary, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        pin_memory=True, num_workers=config['num_worker'])
    hits = torch.zeros(6, dtype=torch.long, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    total = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, batch in enumerate(loader, 1):
            data, target, repaired, observed, gate = (item.to(device, non_blocking=True) for item in batch)
            active = gate > 0
            no_repair = active & ~repaired.any(dim=(1, 2))
            base = repair_logits(model, repair, data, repaired) if dataset.count else model(data)
            candidate = base + gate[:, None] * auxiliary(data, observed).float()
            finite &= torch.isfinite(base).all() & torch.isfinite(candidate).all()
            plain, enhanced = base.argmax(dim=1) == target, candidate.argmax(dim=1) == target
            fixed, broken = ~plain & enhanced, plain & ~enhanced
            hits += torch.stack((plain.sum(), fixed.sum(), broken.sum(), active.sum(),
                                 no_repair.sum(), (fixed & no_repair).sum() - (broken & no_repair).sum()))
            total += len(target)
            if step % 150 == 0 or step == len(loader):
                print(f'  Evaluated {total}/{len(dataset)} samples.', flush=True)
    if total != len(dataset) or not finite.item():
        raise RuntimeError('Incomplete evaluation or non-finite predictions.')
    base, fixed, broken, active, no_repair, net_no_repair = hits.tolist()
    if not dataset.count and (fixed or broken or active):
        raise RuntimeError('The auxiliary branch changed the clean condition.')
    return dict(samples=total, auxiliary_active_samples=active, active_without_interpolation=no_repair,
                bidirectional_repair=100 * base / total,
                bidirectional_repair_visible_evidence=100 * (base + fixed - broken) / total,
                delta_pp=100 * (fixed - broken) / total, fixed=fixed, broken=broken,
                delta_without_interpolation_pp=100 * net_no_repair / no_repair if no_repair else '')


def run(args):
    config, receipt, saved, weights = load_parallel_source(args)
    window_hash = digest(args.windows)
    if window_hash != saved['source_windows_sha256']:
        raise ValueError('Expected the same full six-level window file used by the main results.')
    torch.manual_seed(config['seed'])
    model, device = load_evaluation_model(config, weights)
    model.requires_grad_(False)
    repairs, repair_receipts = load_repairs(args.run.parent, model, receipt, saved)
    repair = repairs['bidirectional'].requires_grad_(False)
    auxiliary = VisibleEvidence(model.num_point, model.num_class).to(device)
    args.out.mkdir(parents=True, exist_ok=False)

    print('Loading NTU60 X-Sub training data with the same simulated occlusion schedule.', flush=True)
    training = Feeder(**dict(config['train_feeder_args'], data_path=str(args.data)))
    if training.split != 'train' or len(training) != SPLIT_SIZES['train']:
        raise ValueError('Expected the full NTU60 X-Sub training split.')
    train(model, repair, auxiliary, TrainingEvidence(training), config, device)
    del training
    auxiliary.eval()
    output_weights = args.out / 'visible_evidence.pt'
    torch.save(auxiliary.state_dict(), output_weights)
    print(f'Saved auxiliary weights: {output_weights}', flush=True)

    test = Feeder(**config['test_feeder_args'])
    if test.split != 'test' or len(test) != SPLIT_SIZES['test']:
        raise ValueError('Expected the full NTU60 X-Sub test split.')
    rows = []
    with np.load(args.windows, allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], test.sample_name)
        for frames in FRAME_COUNTS:
            print(f'Evaluating {frames} masked frames.', flush=True)
            dataset = TestEvidence(test, windows[f'frames_{frames}_seed_{SEED}'], frames, mask_all_copies=True)
            row = dict(frames=frames, mask_seed=SEED if frames else '',
                       **evaluate(model, repair, auxiliary, dataset, config, device))
            rows.append(row)
            print(f'  Main {row[MODELS[0]]:.3f}%, with auxiliary {row[MODELS[1]]:.3f}%, '
                  f'change {row["delta_pp"]:+.3f} pp.', flush=True)
    summary, _ = summarize([dict(model=model, train_seed=config['seed'], frames=row['frames'], top1=row[model])
                            for model in MODELS for row in rows], FRAME_COUNTS)
    write_csv(args.out / 'summary.csv', summary)
    write_csv(args.out / 'comparison.csv', rows)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    json_write(args.out / 'metadata.json', dict(
        git_commit=revision, checkpoint=receipt, bidirectional_repair=repair_receipts['bidirectional'],
        auxiliary_epochs=EPOCHS, optimizer='AdamW', learning_rate=LR, weight_decay=WEIGHT_DECAY,
        train_seed=config['seed'], frame_counts=FRAME_COUNTS, mask_seed=SEED, mask_policy='all_copies',
        source_windows_sha256=window_hash,
        artifacts={name: digest(args.out / name) for name in ('summary.csv', 'comparison.csv', 'visible_evidence.pt')}))
    print(f'Saved full table: {args.out / "summary.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--run', type=Path, default=RUN_ROOT / 'parallel_mamba')
    parser.add_argument('--windows', type=Path, default=DEFAULT_OUT.parent / 'ctrgcn_frame300_clean24'
                        / 'results' / 'windows.npz')
    parser.add_argument('--out', type=Path, default=RUN_ROOT / 'visible_evidence_seed2026')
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
    run(args)


if __name__ == '__main__':
    main()
