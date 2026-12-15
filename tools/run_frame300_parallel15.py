"""Matched backbone and frozen-branch experiments. The standalone entry runs 15 epochs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, InterpolatedFrames, window_starts
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import (
    CTRGCN_24, DEFAULT_OUT, SHUTDOWN, SPLIT_SIZES, configured_feeder, evaluate, evaluate_top1, json_write,
    load_completed_evaluation, load_evaluation_model, train, verify_all_copies_report,
)
from tools.run_frame300_gap_repair import (
    LEARNING_RATE as REPAIR_LR, REPAIR_EPOCHS, WEIGHT_DECAY as REPAIR_WD, RepairTrainingPairs, train as train_repair,
)
from tools.run_frame300_parallel_suite import BATCH_SIZE, suite_config
from tools.run_frame300_visible_evidence import (
    EPOCHS as AUX_EPOCHS, LR as AUX_LR, WEIGHT_DECAY as AUX_WD, TestEvidence, TrainingEvidence,
    evaluate as evaluate_auxiliary, train as train_auxiliary,
)
from tools.run_frame_occlusion import summarize, write_csv


EPOCHS = 15
STEPS = [9, 13]
EXTRA_CHECKPOINTS = [24, 26, 28]
SEED = MASK_SEEDS[0]
BACKBONES = ('ctrgcn', 'parallel_mamba')
FINAL_MODELS = ('ctrgcn_zero', 'ctrgcn_interp', 'parallel_mamba_zero', 'parallel_mamba_interp',
                'bidirectional_repair', 'bidirectional_repair_visible_evidence')


def backbone_config(args, variant):
    config = suite_config(args, variant)
    if args.epochs == 30:
        config.update(num_epoch=30, warm_up_epoch=2, step=[18, 26], base_lr=0.025,
                      lr_decay_rate=0.1, checkpoint_epochs=EXTRA_CHECKPOINTS)
    else:
        config.update(num_epoch=EPOCHS, step=STEPS)
    if args.ntu120_xset:
        config['feeder'] = 'feeders.feeder_ntu120_frame300.Feeder'
        config['model_args']['num_class'] = 120
    return config


def train_backbone(args, variant, data_sha256, revision, windows, source_window_hash):
    config = backbone_config(args, variant)
    stage = args.out / variant
    stage.mkdir(exist_ok=True)
    print(f'{variant}: {config["num_epoch"]} clean epochs, LR {config["base_lr"]}, '
          f'warm-up {config["warm_up_epoch"]}, steps {config["step"]}.', flush=True)
    receipt = train(config, data_sha256, revision, preset=variant, run_smoke=False)
    report = stage / 'results'
    if not report.exists():
        evaluate(config, receipt, report, preset=variant, mask_all_copies=True,
                 reference_windows=windows, frame_counts=FRAME_COUNTS, model_name=variant,
                 test_samples=args.split_sizes['test'], split_name=args.split_name)
    metadata = verify_all_copies_report(report, receipt)
    if (metadata['source_windows_sha256'] != source_window_hash or metadata['scores']['model'] != variant
            or metadata['split'] != f'{args.split_name} test' or metadata['samples'] != args.split_sizes['test']):
        raise ValueError(f'Backbone evaluation provenance does not match: {report}')
    print(f'{variant}: clean Top-1 {metadata["scores"]["frames_0"]:.3f}%.', flush=True)
    return config, receipt, metadata


def interp_scores(model, test, windows, config, device, clean, variant):
    scores = {0: clean}
    for count in FRAME_COUNTS[1:]:
        dataset = InterpolatedFrames(test, windows[count], count)
        scores[count] = evaluate_top1(model, dataset, config, device)
        print(f'{variant} + interpolation, {count} frames: {scores[count]:.3f}%.', flush=True)
    return {str(count): scores[count] for count in FRAME_COUNTS}


def fitted_branch(path, module, expected, fit):
    path.mkdir(exist_ok=True)
    weights = path / 'weights.pt'
    metadata = path / 'completed.json'
    if metadata.exists():
        record = json.loads(metadata.read_text(encoding='utf-8'))
        if record['settings'] != expected or digest(weights) != record['sha256']:
            raise ValueError(f'Saved training receipt or weights do not match: {path}')
        module.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        print(f'Reusing verified branch weights: {weights}', flush=True)
    else:
        fit()
        torch.save(module.state_dict(), weights)
        record = dict(settings=expected, weights=str(weights), sha256=digest(weights))
        json_write(metadata, record)
        print(f'Saved branch weights: {weights}', flush=True)
    return module.eval().requires_grad_(False), record


def checked_test(config, window_file, *, test_samples=SPLIT_SIZES['test']):
    test = configured_feeder(config, 'test')
    if len(test) != test_samples or test.split != 'test':
        raise ValueError(f'Expected all {test_samples} test samples.')
    with np.load(window_file, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['samples'], test.sample_name)
        windows = {count: archive[f'frames_{count}_seed_{SEED}'] for count in FRAME_COUNTS}
    return test, windows


def reference_windows(args, data_sha256):
    if args.ntu120_xset or args.epochs == 30:
        config = backbone_config(args, 'ctrgcn')
        train_set = configured_feeder(config, 'train')
        if len(train_set) != args.split_sizes['train']:
            raise ValueError(f'Unexpected training split for {args.split_name}.')
        del train_set
        test = configured_feeder(config, 'test')
        if len(test) != args.split_sizes['test']:
            raise ValueError(f'Unexpected test split for {args.split_name}.')
        windows = dict(samples=test.sample_name, **{f'frames_{n}_seed_{SEED}': window_starts(len(test), n, SEED)
                                                   for n in FRAME_COUNTS})
        if args.epochs == 30:
            previous = args.out.with_name('frame300_parallel15')
            if (previous / 'suite.json').is_file():
                saved = json.loads((previous / 'suite.json').read_text(encoding='utf-8'))
                path = previous / 'windows.npz'
                if (saved['backbones']['parallel_mamba']['data_sha256'] != data_sha256
                        or saved['artifacts']['windows.npz'] != digest(path)):
                    raise ValueError(f'15-epoch data or window checksum mismatch: {previous}')
                with np.load(path, allow_pickle=False) as archive:
                    for key, values in windows.items():
                        np.testing.assert_array_equal(archive[key], values)
                print(f'Confirmed identical windows to the 15-epoch run: {path}', flush=True)
                return path, saved['artifacts']['windows.npz']
        window_file = args.out / 'reference_windows.npz'
        if window_file.exists():
            with np.load(window_file, allow_pickle=False) as saved:
                for key, values in windows.items():
                    np.testing.assert_array_equal(saved[key], values)
        else:
            with tempfile.TemporaryDirectory(dir=args.out) as directory:
                temporary = Path(directory) / window_file.name
                np.savez_compressed(temporary, **windows)
                temporary.replace(window_file)
        print(f'Shared {args.split_name} windows: {window_file}', flush=True)
        return window_file, digest(window_file)

    reference = SimpleNamespace(out=args.reference_run, data=args.data, device=args.device, batch_size=None)
    reference_config, reference_receipt, _, _ = load_completed_evaluation(reference, data_sha256=data_sha256)
    report = args.reference_run / 'results'
    mask_metadata = verify_all_copies_report(report, reference_receipt)
    if (reference_receipt['epoch'] != 24 or reference_config['model'] != 'model.ctrgcn.Model'
            or mask_metadata['scores']['model'] != CTRGCN_24):
        raise ValueError('Expected the archived CTR-GCN mask reference.')
    return report / 'windows.npz', mask_metadata['artifacts']['windows.npz']


def prepare(args):
    print(f'Checking {args.split_name} data and six-level mask file.', flush=True)
    data_sha256 = digest(args.data, show_progress=True)
    window_file, window_hash = reference_windows(args, data_sha256)

    for variant in BACKBONES:
        work_dir = args.out / variant / 'train'
        if work_dir.exists() and not (work_dir / 'completed.json').is_file():
            raise RuntimeError(f'Unfinished backbone training at {work_dir}.')
        if not work_dir.exists():
            print(f'CUDA preflight: {variant}.', flush=True)
            subprocess.run([sys.executable, '-u', '-c', 'import json, sys; '
                            'from tools.run_frame300_baseline import smoke; smoke(json.load(sys.stdin))'],
                           input=json.dumps(backbone_config(args, variant)), text=True, cwd=ROOT, check=True)
    return data_sha256, window_file, window_hash


def run_experiment(args, revision, data_sha256, window_file, window_hash):
    stages = {}
    for variant in BACKBONES:
        torch.cuda.empty_cache()
        stages[variant] = train_backbone(args, variant, data_sha256, revision, window_file, window_hash)
    config, receipt, _ = stages['parallel_mamba']
    test, windows = checked_test(config, window_file, test_samples=args.split_sizes['test'])

    interpolation_file = args.out / 'interpolation.json'
    interpolation_inputs = dict(window_sha256=window_hash, checkpoints={
        variant: stages[variant][1] for variant in BACKBONES})
    if interpolation_file.exists():
        interpolation = json.loads(interpolation_file.read_text(encoding='utf-8'))
        if interpolation['inputs'] != interpolation_inputs:
            raise ValueError(f'Interpolation inputs changed: {interpolation_file}')
        scores = interpolation['scores']
    else:
        scores = {}
        for variant, (model_config, backbone_receipt, metadata) in stages.items():
            backbone, device = load_evaluation_model(model_config, backbone_receipt['checkpoint'])
            scores[variant] = interp_scores(backbone, test, windows, model_config, device,
                                            metadata['scores']['frames_0'], variant)
            del backbone
        json_write(interpolation_file, dict(inputs=interpolation_inputs, scores=scores))
    del test

    print('Training the gap repair and visible-evidence branches.', flush=True)
    torch.manual_seed(config['seed'])
    model, device = load_evaluation_model(config, receipt['checkpoint'])
    model.requires_grad_(False)
    train_set = configured_feeder(config, 'train')
    if train_set.split != 'train' or len(train_set) != args.split_sizes['train']:
        raise ValueError(f'Expected the full {args.split_name} training split.')
    repair = BidirectionalGapRepair(model.temporal_branch)
    settings = dict(backbone=receipt, source_windows_sha256=window_hash, git_commit=revision,
                    train_seed=config['seed'], optimizer='AdamW')
    repair, repair_receipt = fitted_branch(
        args.out / 'gap_repair', repair,
        dict(settings, direction='bidirectional', epochs=REPAIR_EPOCHS, learning_rate=REPAIR_LR,
             weight_decay=REPAIR_WD),
        lambda: train_repair(model, repair, RepairTrainingPairs(train_set), config, device))
    torch.manual_seed(config['seed'])
    auxiliary = VisibleEvidence(model.num_point, model.num_class).to(device)
    auxiliary, auxiliary_receipt = fitted_branch(
        args.out / 'visible_evidence', auxiliary,
        dict(settings, gap_repair_sha256=repair_receipt['sha256'], epochs=AUX_EPOCHS,
             learning_rate=AUX_LR, weight_decay=AUX_WD),
        lambda: train_auxiliary(model, repair, auxiliary, TrainingEvidence(train_set), config, device))
    del train_set

    test, windows = checked_test(config, window_file, test_samples=args.split_sizes['test'])
    rows = []
    for count in FRAME_COUNTS:
        print(f'Final table: evaluating {count} masked frames.', flush=True)
        dataset = TestEvidence(test, windows[count], count, mask_all_copies=True)
        row = dict(frames=count, mask_seed=SEED if count else '',
                   **evaluate_auxiliary(model, repair, auxiliary, dataset, config, device))
        for variant, (_, _, metadata) in stages.items():
            row[f'{variant}_zero'] = metadata['scores'][f'frames_{count}']
            row[f'{variant}_interp'] = scores[variant][str(count)]
        rows.append(row)
        print(f'  CTR-GCN + interp {row["ctrgcn_interp"]:.3f}%, Mamba + interp '
              f'{row["parallel_mamba_interp"]:.3f}%, complete '
              f'{row["bidirectional_repair_visible_evidence"]:.3f}%.', flush=True)
    summary, _ = summarize([dict(model=variant, train_seed=config['seed'], frames=row['frames'], top1=row[variant])
                            for variant in FINAL_MODELS for row in rows], FRAME_COUNTS)
    by_variant = {row['model']: row for row in summary}
    write_csv(args.out / 'summary.csv', [by_variant[variant] for variant in FINAL_MODELS])
    write_csv(args.out / 'comparison.csv', rows)
    shutil.copyfile(window_file, args.out / 'windows.npz')
    if digest(args.out / 'windows.npz') != window_hash:
        raise ValueError('The archived window file failed verification.')
    files = ('summary.csv', 'comparison.csv', 'interpolation.json', 'windows.npz')
    json_write(args.out / 'suite.json', dict(
        git_commit=revision, split=args.split_name, backbone_epochs=config['num_epoch'],
        lr_steps=config['step'], warm_up_epoch=config['warm_up_epoch'], batch_size=BATCH_SIZE,
        mask_seed=SEED, frame_counts=FRAME_COUNTS, mask_policy='all_copies', source_windows_sha256=window_hash,
        backbones={variant: stages[variant][2] for variant in BACKBONES},
        gap_repair=repair_receipt, visible_evidence=auxiliary_receipt,
        artifacts={name: digest(args.out / name) for name in files}))
    for variant in FINAL_MODELS:
        row = by_variant[variant]
        print(f'{variant}: clean {row["frames_0"]:.3f}%, occluded mean {row["occluded_mean"]:.3f}%.', flush=True)
    print(f'Saved and verified final table: {args.out / "summary.csv"}', flush=True)
    if args.epochs == 30:
        from tools.run_frame300_visible_evidence_replication import replicate

        out = args.out / 'visible_evidence_replication'
        if not out.exists():
            source = dict(split=args.split_name, backbone=receipt, gap_repair=repair_receipt,
                          visible_evidence=auxiliary_receipt, windows_sha256=window_hash)
            means = {name: row['occluded_mean'] for name, row in by_variant.items()}
            replicate(out, config, model, repair, auxiliary, test, device, source, means)


def run(args):
    if args.shutdown:
        check_shutdown_command(SHUTDOWN)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    run_experiment(args, revision, *prepare(args))
    if args.shutdown:
        os.sync()
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(epochs=EPOCHS)
    parser.add_argument('--ntu120-xset', action='store_true', help='Use the official NTU120 cross-setup split.')
    parser.add_argument('--data', type=Path, help='Input archive. For NTU120, use the prepared X-Sub Frame300 archive.')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--reference-run', type=Path, default=DEFAULT_OUT.with_name('ctrgcn_frame300_clean24'))
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or args.device < 0:
        parser.error('Use the Linux CUDA environment and a nonnegative device index.')
    args.split_name, args.split_sizes = 'NTU60 X-Sub', SPLIT_SIZES
    if args.ntu120_xset:
        from feeders.feeder_ntu120_frame300 import SPLIT_SIZES as NTU120_SIZES

        args.split_name, args.split_sizes = 'NTU120 X-Set', NTU120_SIZES
        args.data = args.data or ROOT / 'data/ntu120/NTU120_CSub_frame300.npz'
        args.out = args.out or ROOT / 'work_dir/ntu120/xset/frame300_parallel15'
    else:
        args.data = args.data or ROOT / 'data/ntu/NTU60_CS.npz'
        args.out = args.out or DEFAULT_OUT.parent / 'frame300_parallel15'
        args.reference_run = args.reference_run.resolve(strict=True)
    args.data = args.data.resolve(strict=True)
    args.out = args.out.resolve()
    if not args.ntu120_xset and (args.out == args.reference_run or args.reference_run in args.out.parents):
        parser.error('Choose an output directory outside the mask reference run.')
    args.out.mkdir(parents=True, exist_ok=True)

    import fcntl

    with (args.out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f'An experiment already holds the run lock in {args.out}\n')
        run(args)


if __name__ == '__main__':
    main()
