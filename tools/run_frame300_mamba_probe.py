"""Train a Mamba branch for two epochs on the frozen 24-epoch NTU60 CTR-GCN."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import (
    CTRGCN_24, DEFAULT_OUT, SPLIT_SIZES, json_write, load_completed_evaluation,
    load_evaluation_model, verify_all_copies_report,
)
from tools.run_frame_occlusion import write_csv


COUNTS = (0, 30, 50)
EPOCHS = 2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01


def train(backbone, branch, loader, device, amp):
    import torch
    from torch.nn import functional as F

    from model.ctrgcn_mamba_probe import paired_logits

    branch.train()
    optimizer = torch.optim.AdamW(branch.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    for epoch in range(1, EPOCHS + 1):
        started = monotonic()
        print(f'Training branch, epoch {epoch}/{EPOCHS}, {len(loader)} batches.', flush=True)
        for step, (data, target, _) in enumerate(loader, 1):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                baseline, adjusted = paired_logits(backbone, branch, data)
                loss = F.cross_entropy(adjusted, target)
            if epoch == 1 and step == 1:
                torch.testing.assert_close(adjusted, baseline.float(), rtol=0, atol=0)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {step}.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 250 == 0 or step == len(loader):
                print(f'  {step}/{len(loader)} batches, loss {loss.item():.4f}', flush=True)
        print(f'Epoch {epoch} finished in {monotonic() - started:.1f} s.', flush=True)
    if not torch.count_nonzero(branch.project.weight).item():
        raise RuntimeError('The branch received no effective projection update.')


def evaluate(backbone, branch, test_loader, device, amp):
    import torch

    from model.ctrgcn_mamba_probe import paired_logits

    fixed = torch.zeros((), device=device, dtype=torch.long)
    broken = torch.zeros_like(fixed)
    baseline_hits = torch.zeros_like(fixed)
    finite = torch.ones((), device=device, dtype=torch.bool)
    samples = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        for step, (data, target, _) in enumerate(test_loader, 1):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            baseline, adjusted = paired_logits(backbone, branch, data)
            finite &= torch.isfinite(baseline).all() & torch.isfinite(adjusted).all()
            original_correct = baseline.argmax(dim=1) == target
            adjusted_correct = adjusted.argmax(dim=1) == target
            fixed += (~original_correct & adjusted_correct).sum()
            broken += (original_correct & ~adjusted_correct).sum()
            baseline_hits += original_correct.sum()
            samples += len(target)
            if step % 150 == 0 or step == len(test_loader):
                print(f'  Evaluated {samples}/{len(test_loader.dataset)} samples.', flush=True)
    if samples != len(test_loader.dataset) or not finite.item():
        raise RuntimeError('Incomplete evaluation or non-finite logits.')
    original, recovered, lost = baseline_hits.item(), fixed.item(), broken.item()
    return dict(samples=samples, baseline_top1=100 * original / samples,
                mamba_probe_top1=100 * (original + recovered - lost) / samples,
                delta_pp=100 * (recovered - lost) / samples, fixed=recovered, broken=lost)


def run(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from feeders.feeder_ntu_frame300 import MASK_SEEDS, Feeder, OccludedFrames
    from model.ctrgcn_mamba_probe import EarlyMambaBranch

    print(f'Verifying NTU60 archive and frozen CTR-GCN: {args.baseline}', flush=True)
    data_sha256 = digest(args.data, show_progress=True)
    source = SimpleNamespace(out=args.baseline, data=args.data, device=args.device, batch_size=None)
    config, receipt, _, checkpoint = load_completed_evaluation(source, data_sha256=data_sha256)
    report = args.baseline / 'results'
    reference = verify_all_copies_report(report, receipt)
    if (receipt['epoch'] != 24 or config['model'] != 'model.ctrgcn.Model'
            or reference['scores']['model'] != CTRGCN_24 or config['model_args']['in_channels'] != 9):
        raise ValueError(f'Expected a matched 24-epoch, 9-channel CTR-GCN run in {args.baseline}.')
    torch.manual_seed(config['seed'])
    backbone, device = load_evaluation_model(config, checkpoint)
    backbone.requires_grad_(False)
    branch = EarlyMambaBranch(backbone).to(device)
    args.out.mkdir(parents=True, exist_ok=False)

    print(f'Loading clean training data. Frozen checkpoint: {checkpoint}', flush=True)
    train_set = Feeder(**dict(config['train_feeder_args'], data_path=str(args.data)))
    if len(train_set) != SPLIT_SIZES['train'] or train_set.split != 'train':
        raise ValueError('Expected the complete NTU60 X-Sub training split.')
    loader = DataLoader(train_set, batch_size=config['batch_size'], shuffle=True,
                        num_workers=config['num_worker'], pin_memory=True,
                        generator=torch.Generator().manual_seed(config['seed']))
    train(backbone, branch, loader, device, config['amp'])
    del loader, train_set
    torch.save(branch.state_dict(), args.out / 'branch.pt')

    branch.eval()
    print('Loading test data and saved occlusion windows.', flush=True)
    test_set = Feeder(**config['test_feeder_args'])
    if len(test_set) != SPLIT_SIZES['test']:
        raise ValueError('Expected the complete NTU60 X-Sub test split.')
    rows = []
    seed = MASK_SEEDS[0]
    with np.load(report / 'windows.npz', allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], test_set.sample_name)
        for count in COUNTS:
            key = f'frames_{count}'
            print(f'Evaluating both models at {count} masked frames.', flush=True)
            dataset = OccludedFrames(test_set, windows[f'{key}_seed_{seed}'], count, mask_all_copies=True)
            test_loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                                     num_workers=config['num_worker'], pin_memory=True)
            row = dict(frames=count, mask_seed=seed if count else '',
                       **evaluate(backbone, branch, test_loader, device, config['amp']),
                       saved_baseline_top1=reference['scores'][key])
            row['baseline_replay_minus_saved_pp'] = row['baseline_top1'] - row['saved_baseline_top1']
            rows.append(row)
            print(f'  CTR-GCN {row["baseline_top1"]:.3f}%, Mamba probe {row["mamba_probe_top1"]:.3f}%, '
                  f'change {row["delta_pp"]:+.3f} pp, '
                  f'baseline replay {row["baseline_replay_minus_saved_pp"]:+.3f} pp vs saved.', flush=True)
        write_csv(args.out / 'comparison.csv', rows)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    json_write(args.out / 'metadata.json', dict(
        revision=revision, source_run=str(args.baseline), frozen_checkpoint=receipt,
        source_windows_sha256=reference['artifacts']['windows.npz'], mask_policy='all_copies',
        branch_epochs=EPOCHS, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        frame_counts=COUNTS, branch_sha256=digest(args.out / 'branch.pt'),
        gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__)))
    print(f'Saved paired comparison: {args.out / "comparison.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--baseline', type=Path, default=DEFAULT_OUT.with_name('ctrgcn_frame300_clean24'))
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT.parent / 'frame300_ctrgcn_mamba_probe')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.baseline = args.baseline.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    run(args)


if __name__ == '__main__':
    main()
