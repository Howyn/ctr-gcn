"""Compare ordinary interpolation with a reliability gate on the Mamba state write."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import DEFAULT_OUT, json_write, load_completed_evaluation, load_evaluation
from tools.run_frame300_parallel_suite import EPOCHS, FRAME_COUNTS
from tools.run_frame_occlusion import write_csv


# One Mamba convolution window: four tokens, two aligned frames per token.
DISTANCE_SCALE_FRAMES = 8


def evaluate(model, dataset, config, device):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    from model.mamba_frame_state import check_standard_scan, prepare_scan, scan
    from tools.run_frame300_state_ablation import controlled_scan_precision

    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        num_workers=config['num_worker'], pin_memory=True)
    branch = model.temporal_branch
    counts = torch.zeros(3, dtype=torch.long, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    samples = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for batch, (data, target, _, distance) in enumerate(loader, 1):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            distance = distance.to(device, non_blocking=True)
            final, early = model.forward_features(data, return_early=True)
            people = final.shape[1]
            tokens = early.mean(dim=-1).transpose(1, 2).contiguous()
            weight = 1 / (1 + distance / DISTANCE_SCALE_FRAMES)
            weight = weight.reshape(tokens.shape[0], tokens.shape[1], 2).mean(dim=2)
            base_logits = model.classify_features(final).float()
            if dataset.count or batch == 1:
                with controlled_scan_precision():
                    normalized = branch.norm(tokens.float())
                    inputs = prepare_scan(branch.mamba, normalized)
                    standard = scan(branch.mamba, inputs, None, 'standard')
                    gated = scan(branch.mamba, inputs, None, 'standard', write_weight=weight)
                    if not dataset.count:
                        check_standard_scan(branch.mamba, normalized, standard)
                        torch.testing.assert_close(standard, gated, rtol=0, atol=0)
                        print('Clean control: standard scan matches upstream and the unit gate.', flush=True)
            if not dataset.count:
                standard = gated = branch.mamba(branch.norm(tokens))
            logits = [base_logits + F.linear(branch.readout(features.to(tokens.dtype), people),
                                             model.fc.weight).float()
                      for features in (standard, gated)]
            finite &= torch.isfinite(logits[0]).all() & torch.isfinite(logits[1]).all()
            plain_correct, gated_correct = (scores.argmax(dim=1) == target for scores in logits)
            counts += torch.stack((plain_correct.sum(), (~plain_correct & gated_correct).sum(),
                                   (plain_correct & ~gated_correct).sum()))
            samples += len(target)
            if batch % 150 == 0 or batch == len(loader):
                print(f'  Evaluated {samples}/{len(dataset)} samples.', flush=True)
    if not finite.item() or samples != len(dataset):
        raise RuntimeError('Non-finite logits or incomplete sample coverage.')
    baseline, fixed, broken = counts.tolist()
    if not dataset.count and (fixed or broken):
        raise RuntimeError('Write gate changed predictions on the clean control.')
    return dict(samples=samples, interp_top1=100 * baseline / samples,
                interp_write_top1=100 * (baseline + fixed - broken) / samples,
                delta_pp=100 * (fixed - broken) / samples, fixed=fixed, broken=broken)


def load_parallel_source(args):
    from feeders.feeder_ntu_frame300 import MASK_SEEDS

    print(f'Checking the NTU60 archive and saved checkpoint in {args.run}.', flush=True)
    data_sha256 = digest(args.data, show_progress=True)
    settings = SimpleNamespace(out=args.run, data=args.data, device=args.device, batch_size=None)
    config, receipt, saved, checkpoint = load_completed_evaluation(settings, data_sha256=data_sha256)
    seed = MASK_SEEDS[0]
    if (receipt['epoch'] != EPOCHS or config['model'] != 'model.ctrgcn_mamba_parallel.Model'
            or config['model_args'].get('use_reliability') is not False
            or saved['mask_policy'] != 'all_copies' or tuple(saved['frame_counts']) != FRAME_COUNTS
            or saved['mask_seeds'] != [seed] or saved['scores']['model'] != 'parallel_mamba'):
        raise ValueError(f'Expected the ordinary parallel Mamba model from the eight-epoch suite: {args.run}')
    return config, receipt, saved, checkpoint


def run(args):
    import numpy as np

    from feeders.feeder_ntu_frame300 import MASK_SEEDS, InterpolatedFrames

    config, receipt, saved, checkpoint = load_parallel_source(args)
    seed = MASK_SEEDS[0]
    print(f'Loading checkpoint: {checkpoint}', flush=True)
    model, feeder, device = load_evaluation(config, checkpoint)
    rows = []
    with np.load(args.run / 'results' / 'windows.npz', allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], feeder.sample_name)
        for count in FRAME_COUNTS:
            key = f'frames_{count}'
            dataset = InterpolatedFrames(feeder, windows[f'{key}_seed_{seed}'], count, include_distances=True)
            print(f'Evaluating {count} masked frames with both scans.', flush=True)
            row = dict(frames=count, mask_seed=seed if count else '', saved_zero_fill_top1=saved['scores'][key],
                       **evaluate(model, dataset, config, device))
            rows.append(row)
            print(f'  Interpolation {row["interp_top1"]:.3f}%, gated write {row["interp_write_top1"]:.3f}%, '
                  f'B - A {row["delta_pp"]:+.3f} pp.', flush=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.interpolation-write-') as temp:
        report = Path(temp)
        write_csv(report / 'comparison.csv', rows)
        json_write(report / 'metadata.json', dict(
            git_commit=revision, checkpoint=receipt, source_windows_sha256=saved['artifacts']['windows.npz'],
            frame_counts=FRAME_COUNTS, mask_seed=seed, mask_policy='all_copies',
            write_gate='1 / (1 + nearest_anchor_distance / scale) on filled frames, averaged by token',
            distance_scale_frames=DISTANCE_SCALE_FRAMES, comparison_sha256=digest(report / 'comparison.csv')))
        report.rename(args.out)
    print(f'Saved results: {args.out / "comparison.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--run', type=Path, default=DEFAULT_OUT.parent / 'frame300_parallel8' / 'parallel_mamba')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT.parent / 'frame300_parallel8' / 'interp_write')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    args.data = args.data.resolve(strict=True)
    args.run = args.run.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
