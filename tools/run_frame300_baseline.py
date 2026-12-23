"""Train one clean NTU60 X-Sub baseline, evaluate frame occlusion, and optionally shut down AutoDL."""

import argparse
import csv
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame_occlusion import summarize, write_csv


CONFIG = ROOT / 'config/nturgbd-cross-subject/ctrgcn_mamba_frame300.yaml'
DEFAULT_OUT = ROOT / 'work_dir/ntu60/xsub/ctrgcn_mamba_frame300'
CLEAN12_OUT = DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_clean12')
CLEAN18_OUT = DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_clean18')
CLEAN24_OUT = DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_clean24')
CTRGCN_24 = 'ctrgcn-24'
MAMBA_MODEL_ARGS = ('mamba_d_state', 'mamba_d_conv', 'mamba_expand')
SHUTDOWN = Path('/usr/bin/shutdown')
SPLIT_SIZES = {'train': 40091, 'test': 16487}
SEGMENT_PRESETS = {
    'segment-readout': dict(use_reliability=False, use_local_motion=False),
    'reliable-readout': dict(use_reliability=True, use_local_motion=False),
    'reliable-readout-local': dict(use_reliability=True, use_local_motion=True),
}
SEGMENT_24_PRESETS = {f'{name}-24': options for name, options in SEGMENT_PRESETS.items()}
READOUT_PRESETS = {**SEGMENT_PRESETS, **SEGMENT_24_PRESETS}


def read_config(args, *, data_sha256=None):
    import yaml

    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    config.update(work_dir=str(args.out / 'train'), device=[args.device])
    if args.preset == 'one-hour':
        config.update(num_epoch=7, warm_up_epoch=1, step=[4, 6])
    elif args.preset == 'clean-12':
        config.update(num_epoch=12, warm_up_epoch=1, step=[7, 10])
    elif args.preset in ('clean-24', CTRGCN_24) or args.preset in SEGMENT_24_PRESETS:
        config.update(num_epoch=24, warm_up_epoch=1, step=[13, 20])
    elif args.preset == 'clean-18' or args.preset in SEGMENT_PRESETS:
        config.update(num_epoch=18, warm_up_epoch=1, step=[10, 15])
    elif args.preset in ('continue-clean-20', 'rotate-clean-18'):
        if args.out.resolve() == CLEAN12_OUT.resolve():
            raise ValueError('Use a separate --out for the continuation run.')
        source = CLEAN12_OUT / 'train'
        snapshot = source / 'launch.yaml'
        receipt = json.loads((source / 'completed.json').read_text(encoding='utf-8'))
        checkpoint = source / Path(receipt['checkpoint']).name
        config = yaml.safe_load(snapshot.read_text(encoding='utf-8'))
        if (receipt['epoch'] != 12 or config['num_epoch'] != 12 or config.get('weights')
                or not config.get('train_final_only') or not checkpoint.name.startswith('runs-12-')):
            raise ValueError(f'Expected the completed clean-12 training run in {source}')
        if data_sha256 is not None and (data_sha256 != receipt['data_sha256']
                or digest(checkpoint) != receipt['checkpoint_sha256']
                or digest(snapshot) != receipt['launch_config_sha256']):
            raise ValueError(f'Continuation inputs differ from the completed clean-12 run in {source}')
        config.update(work_dir=str(args.out / 'train'), device=[args.device], weights=str(checkpoint), start_epoch=12,
                      warm_up_epoch=0, lr_decay_rate=0.25)
        if args.preset == 'rotate-clean-18':
            config.update(num_epoch=18, base_lr=0.0005, step=[16])
            config['train_feeder_args']['rotation_radians'] = 0.2
        else:
            config.update(num_epoch=20, base_lr=0.001, step=[17])
    if args.preset == CTRGCN_24:
        config['model'] = 'model.ctrgcn.Model'
        for key in MAMBA_MODEL_ARGS:
            config['model_args'].pop(key)
    elif args.preset in READOUT_PRESETS:
        config['model'] = 'model.ctrgcn_mamba_segment.Model'
        config['model_args'].update(READOUT_PRESETS[args.preset])
    if args.batch_size is not None:
        config.update(batch_size=args.batch_size, test_batch_size=args.batch_size)
    for split in SPLIT_SIZES:
        config[f'{split}_feeder_args']['data_path'] = str(args.data)
    return config


def configured_model(config):
    module, name = config['model'].rsplit('.', 1)
    return getattr(import_module(module), name)(**config['model_args'])


def check_archive(path):
    from tools.audit_occlusion import npz_shape

    for split, size in SPLIT_SIZES.items():
        if (npz_shape(path, f'x_{split}') != (size, 300, 150)
                or npz_shape(path, f'y_{split}') != (size, 60)):
            raise ValueError(f'Expected the prepared NTU60 X-Sub {split} split in {path}')


def smoke(config):
    import numpy as np
    import torch

    from feeders.feeder_ntu_frame300 import frame_features
    from tools.check_mamba import run_backward_check

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for this experiment.')
    torch.set_num_threads(config['cpu_threads'])
    torch.manual_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = config['fast']
    torch.backends.cudnn.allow_tf32 = config['fast']
    torch.backends.cudnn.benchmark = config['fast']
    device = torch.device('cuda', config['device'][0])
    model = configured_model(config).to(device)
    rng = np.random.default_rng(config['seed'])
    samples = [frame_features(rng.standard_normal((3, 111, 25, 2), dtype=np.float32))
               for _ in range(config['batch_size'])]
    data = torch.from_numpy(np.stack(samples)).to(device)
    labels = torch.arange(len(data), device=device) % config['model_args']['num_class']
    optimizer = torch.optim.SGD(model.parameters(), lr=config['base_lr'] / max(1, config['warm_up_epoch']),
                                momentum=0.9, nesterov=config['nesterov'],
                                weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
    parallel = config['model'] == 'model.ctrgcn_mamba_parallel.Model'
    if parallel:
        checked_parameter = 'temporal_branch.project.weight'
    elif config['model'] in ('model.ctrgcn.Model', 'model.agcn_joint.Model'):
        checked_parameter = 'fc.weight'
    elif config['model'] == 'model.st_gcn_joint.Model':
        checked_parameter = 'classifier.weight'
    else:
        checked_parameter = 'temporal_mamba.in_proj.weight'
    run_backward_check(model, optimizer, scaler, data, labels, config['amp'], required_steps=2 if parallel else 1,
                       checked_parameter=checked_parameter)
    if parallel:
        gradient = model.temporal_branch.mamba.in_proj.weight.grad
        if gradient is None or not gradient.ne(0).any().item():
            raise RuntimeError('Mamba did not receive a gradient after the zero projection was updated.')
    if config['model'] == 'model.ctrgcn_mamba_segment.Model':
        trained_layers = [model.segment_readout.score[-1]]
        if model.local_motion is not None:
            trained_layers.append(model.local_motion.project)
        if any(layer.weight.grad is None or not layer.weight.grad.ne(0).any().item() for layer in trained_layers):
            raise RuntimeError('A new readout layer did not receive a nonzero training gradient.')
    if config['model'] == 'model.ctrgcn_mamba_segment.Model' or (parallel and model.use_reliability):
        model.eval()
        masked = data[:1].expand(2, -1, -1, -1, -1).clone()
        masked[0, :, 20:70] = 0
        masked[0, 6:, 19] = 0
        masked[1] = 0
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
            output = model(masked)
        if not torch.isfinite(output).all().item():
            raise RuntimeError('The new readout produced nonfinite logits on missing observations.')
        print('CUDA readout passed partial and fully missing inputs.', flush=True)
    print(f'CUDA forward and backward passed for {tuple(data.shape)} on {torch.cuda.get_device_name(device)}.',
          flush=True)


def json_write(path, content):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(content, stream, indent=2, allow_nan=False)
            stream.write('\n')
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(config, data_sha256, revision, *, preset, run_smoke=True, timeout=None):
    import yaml

    work = Path(config['work_dir'])
    snapshot = work / 'launch.yaml'
    record = work / 'completed.json'
    expected = {'data_sha256': data_sha256, 'git_commit': revision,
                'epoch': config['num_epoch'], 'training_seed': config['seed']}
    if config.get('weights'):
        expected.update(initial_checkpoint=config['weights'], resumed_from_epoch=config['start_epoch'],
                        initial_checkpoint_sha256=digest(config['weights']),
                        continuation='weights_only')
    if work.exists():
        if not record.is_file():
            raise RuntimeError(f'Incomplete training found at {work}. Use a fresh --out for retraining.')
        if yaml.safe_load(snapshot.read_text(encoding='utf-8')) != config:
            raise ValueError(f'Completed training used a different configuration: {snapshot}')
        saved = json.loads(record.read_text(encoding='utf-8'))
        if any(saved[key] != value for key, value in expected.items()):
            raise ValueError(f'Completed training used a different data file or code revision: {record}')
    else:
        # A failed CUDA probe leaves the training directory available for a retry.
        subprocess.run([sys.executable, str(ROOT / 'main.py'), '--help'], cwd=ROOT,
                       stdout=subprocess.DEVNULL, check=True)
        if run_smoke:
            probe = [sys.executable, '-u', str(Path(__file__).resolve()), '--smoke-only',
                     '--device', str(config['device'][0]), '--batch-size', str(config['batch_size'])]
            if preset != 'standard':
                probe.append(f'--{preset}')
            subprocess.run(probe, cwd=ROOT, check=True)
        work.mkdir()
        snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        training_log = work / 'training_console.log'
        print(f'Training log: {training_log}', flush=True)
        with training_log.open('w', encoding='utf-8') as console:
            subprocess.run([sys.executable, '-u', str(ROOT / 'main.py'), '--config', str(snapshot)],
                           cwd=ROOT, stdout=console, stderr=subprocess.STDOUT, check=True, timeout=timeout)
        saved = None

    matches = list(work.glob(f'runs-{config["num_epoch"]}-*.pt'))
    if len(matches) != 1 or matches[0].stat().st_size == 0:
        raise ValueError(f'Expected exactly one nonempty final-epoch checkpoint in {work}')
    checkpoint = matches[0]
    receipt = dict(expected, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                   launch_config_sha256=digest(snapshot))
    if saved is not None:
        if saved != receipt:
            raise ValueError(f'Completed training artifacts have changed: {work}')
    else:
        json_write(record, receipt)
    print(f'Final checkpoint verified: {checkpoint}', flush=True)
    return receipt


def load_evaluation_model(config, checkpoint):
    import torch

    device = torch.device('cuda', config['device'][0])
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = config['fast']
    torch.backends.cudnn.allow_tf32 = config['fast']
    torch.backends.cudnn.benchmark = config['fast']
    model = configured_model(config).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return model, device


def configured_feeder(config, split):
    module, name = config.get('feeder', 'feeders.feeder_ntu_frame300.Feeder').rsplit('.', 1)
    return getattr(import_module(module), name)(**config[f'{split}_feeder_args'])


def load_evaluation(config, checkpoint, *, test_samples=SPLIT_SIZES['test']):
    model, device = load_evaluation_model(config, checkpoint)
    feeder = configured_feeder(config, 'test')
    if len(feeder) != test_samples:
        raise ValueError(f'Expected {test_samples} samples in the complete test split.')
    return model, feeder, device


def evaluate_top1(model, dataset, config, device, *, show_progress=False):
    import torch

    loader = torch.utils.data.DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                                         num_workers=config['num_worker'], pin_memory=True)
    batches = len(loader)
    progress_interval = max(1, (batches + 3) // 4)
    hits = torch.zeros((), dtype=torch.long, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    total = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for batch, (data, target, _, *observations) in enumerate(loader, start=1):
            data = data.to(device, non_blocking=True)
            if observations:
                logits = model(data, observed=observations[0].to(device, non_blocking=True))
            else:
                logits = model(data)
            target = target.to(device, non_blocking=True)
            finite &= torch.isfinite(logits).all()
            hits += (logits.argmax(1) == target).sum()
            total += len(target)
            if show_progress and (batch % progress_interval == 0 or batch == batches):
                print(f'    {total}/{len(dataset)} samples', flush=True)
    if total != len(dataset) or not finite.item():
        raise RuntimeError(f'Incomplete evaluation or non-finite logits for {dataset.count} frames.')
    return 100 * hits.item() / total


def evaluate(config, receipt, report, *, preset, mask_all_copies=False, checkpoint=None, reference_windows=None,
             frame_counts=None, model_name=None, test_samples=SPLIT_SIZES['test'], split_name='NTU60 X-Sub'):
    import numpy as np
    import torch

    from feeders.feeder_ntu_frame300 import (ALIGNED_FRAMES, FRAME_COUNTS, MASK_SEEDS, OCCLUSION_PREFIX,
                                            OccludedFrames, window_starts)

    model, feeder, device = load_evaluation(config, checkpoint or receipt['checkpoint'], test_samples=test_samples)
    clean_only = not mask_all_copies and preset in (
        'clean-12', 'clean-18', 'clean-24', 'continue-clean-20', 'rotate-clean-18')
    if frame_counts is None:
        frame_counts = (0,) if clean_only else FRAME_COUNTS
    mask_seeds = MASK_SEEDS[:1] if preset == 'one-hour' or mask_all_copies else MASK_SEEDS
    if model_name is None:
        model_name = preset if preset in READOUT_PRESETS or preset == CTRGCN_24 else 'ctrgcn_mamba_frame300'
    fixed = {}
    if reference_windows is not None:
        with np.load(reference_windows, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['samples'], feeder.sample_name)
            fixed = {name: archive[name] for name in archive.files if name != 'samples'}
    windows, rows = {}, []
    for count in frame_counts:
        for seed in (mask_seeds if count else (MASK_SEEDS[0],)):
            key = f'frames_{count}_seed_{seed}'
            starts = fixed[key] if reference_windows is not None else window_starts(len(feeder), count, seed)
            windows[key] = starts
            dataset = OccludedFrames(feeder, starts, count, mask_all_copies=mask_all_copies and count > 0)
            top1 = evaluate_top1(model, dataset, config, device)
            print(f'{count} frames, seed {seed if count else "clean"}: {top1:.3f}% ({len(feeder)} samples)',
                  flush=True)
            rows.append(dict(model=model_name, train_seed=config['seed'], frames=count,
                             mask_seed=seed if count else '', top1=top1))

    if clean_only:
        run_rows = [dict(model=rows[0]['model'], train_seed=config['seed'], frames_0=rows[0]['top1'])]
    else:
        run_rows, _ = summarize(rows, frame_counts)
    with tempfile.TemporaryDirectory(dir=report.parent, prefix='.frame300-eval-') as directory:
        temporary = Path(directory)
        write_csv(temporary / 'per_mask.csv', rows)
        write_csv(temporary / 'summary.csv', run_rows)
        np.savez_compressed(temporary / 'windows.npz', samples=feeder.sample_name, **windows)
        artifacts = {name: digest(temporary / name) for name in ('per_mask.csv', 'summary.csv', 'windows.npz')}
        provenance = {} if reference_windows is None else {'source_windows_sha256': digest(reference_windows)}
        json_write(temporary / 'baseline.json', dict(receipt, scores=run_rows[0], artifacts=artifacts,
                   aligned_frames=ALIGNED_FRAMES, occlusion_prefix=OCCLUSION_PREFIX, frame_counts=frame_counts,
                   mask_seeds=() if clean_only else mask_seeds, split=f'{split_name} test', samples=len(feeder),
                   mask_policy='all_copies' if mask_all_copies else 'window_only',
                   gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__), **provenance))
        temporary.rename(report)


def verify_report(report, receipt):
    metadata = json.loads((report / 'baseline.json').read_text(encoding='utf-8'))
    if any(metadata[key] != value for key, value in receipt.items()):
        raise ValueError(f'Evaluation report does not match the final checkpoint: {report}')
    for name in ('per_mask.csv', 'summary.csv', 'windows.npz'):
        if digest(report / name) != metadata['artifacts'][name]:
            raise ValueError(f'Evaluation artifact was changed: {report / name}')
    return metadata


def verify_all_copies_report(report, receipt):
    from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS

    metadata = verify_report(report, receipt)
    if (metadata['mask_policy'] != 'all_copies' or tuple(metadata['frame_counts']) != FRAME_COUNTS
            or tuple(metadata['mask_seeds']) != MASK_SEEDS[:1]):
        raise ValueError(f'Expected all six baseline levels and their original windows in {report}')
    return metadata


def load_completed_evaluation(args, *, data_sha256=None):
    import yaml

    train_dir = args.out / 'train'
    report = args.out / 'results'
    snapshot = train_dir / 'launch.yaml'
    receipt = json.loads((train_dir / 'completed.json').read_text(encoding='utf-8'))
    metadata = verify_report(report, receipt)
    checkpoint = train_dir / Path(receipt['checkpoint']).name
    for path, key in ((snapshot, 'launch_config_sha256'), (checkpoint, 'checkpoint_sha256')):
        if digest(path) != receipt[key]:
            raise ValueError(f'Expected the original evaluation input: {path}')
    archive_digest = digest(args.data) if data_sha256 is None else data_sha256
    if archive_digest != receipt['data_sha256']:
        raise ValueError(f'Expected the original evaluation input: {args.data}')

    config = yaml.safe_load(snapshot.read_text(encoding='utf-8'))
    config['device'] = [args.device]
    config['test_feeder_args']['data_path'] = str(args.data)
    if args.batch_size is not None:
        config['test_batch_size'] = args.batch_size
    return config, receipt, metadata, checkpoint


def evaluate_all_copies(args):
    config, receipt, _, checkpoint = load_completed_evaluation(args)
    report = args.out / 'results_all_copies'
    reference_windows = None
    if args.preset == 'clean-24':
        if (receipt['epoch'] != 24 or config['num_epoch'] != 24
                or config['model'] != 'model.ctrgcn_mamba.Model'):
            raise ValueError('Expected the saved 24-epoch standard Mamba baseline.')
        reference = args.reference_run or CLEAN18_OUT
        reference_receipt = json.loads((reference / 'train/completed.json').read_text(encoding='utf-8'))
        reference_report = reference / 'results_all_copies'
        if reference_receipt['epoch'] != 18 or reference_receipt['data_sha256'] != receipt['data_sha256']:
            raise ValueError('Expected the original 18-epoch windows for the same data archive.')
        verify_all_copies_report(reference_report, reference_receipt)
        reference_windows = reference_report / 'windows.npz'
    if not report.exists():
        print(f'Evaluating the saved checkpoint across all frame counts: {checkpoint}', flush=True)
        evaluate(config, receipt, report, preset=args.preset, mask_all_copies=True, checkpoint=checkpoint,
                 reference_windows=reference_windows)
    metadata = verify_all_copies_report(report, receipt)
    if reference_windows is not None:
        import numpy as np

        with np.load(reference_windows, allow_pickle=False) as expected, \
                np.load(report / 'windows.npz', allow_pickle=False) as actual:
            if set(actual.files) != set(expected.files):
                raise ValueError(f'Unexpected evaluation windows: {report}')
            for key in expected.files:
                np.testing.assert_array_equal(actual[key], expected[key], err_msg=f'Window mismatch: {key}')
    print(f'All-copies occluded mean: {metadata["scores"]["occluded_mean"]:.3f}%', flush=True)
    print(f'Saved results: {report / "summary.csv"}', flush=True)


def audit_frame_copies(args):
    import numpy as np

    from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, OccludedFrames

    report = args.out / 'results'
    config, receipt, metadata, checkpoint = load_completed_evaluation(args)
    all_counts = args.audit_frame_copies == 'all'
    counts = FRAME_COUNTS[1:] if all_counts else (50,)
    seed = MASK_SEEDS[0]
    with (report / 'per_mask.csv').open(encoding='utf-8', newline='') as stream:
        original = {int(row['frames']): float(row['top1']) for row in csv.DictReader(stream)
                    if row['mask_seed'] == str(seed)}
    if any(count not in original for count in counts):
        raise ValueError(f'Missing original scores for audit conditions in {report}')
    model, feeder, device = load_evaluation(config, checkpoint)
    with np.load(report / 'windows.npz') as windows:
        np.testing.assert_array_equal(windows['samples'], feeder.sample_name)
        starts = {count: windows[f'frames_{count}_seed_{seed}'] for count in counts}

    print(f'Auditing the saved {list(counts)}-frame windows on {len(feeder)} test samples.', flush=True)
    rows = []
    for count in counts:
        dataset = OccludedFrames(feeder, starts[count], count, mask_all_copies=True)
        masked = evaluate_top1(model, dataset, config, device)
        rows.append(dict(frames=count, window_only_top1=original[count], all_copies_top1=masked,
                         drop_pp=original[count] - masked))
        print(f'{count} frames: window only {original[count]:.3f}%; all copies {masked:.3f}%; '
              f'drop {original[count] - masked:+.3f} pp.', flush=True)

    audit = dict(checkpoint=str(checkpoint), checkpoint_sha256=receipt['checkpoint_sha256'],
                 data_sha256=receipt['data_sha256'], windows_sha256=metadata['artifacts']['windows.npz'],
                 mask_seed=seed, samples=len(feeder), clean_top1=metadata['scores']['frames_0'])
    if all_counts:
        audit.update(per_condition=rows, window_only_occluded_mean=float(np.mean([original[n] for n in counts])),
                     all_copies_occluded_mean=float(np.mean([row['all_copies_top1'] for row in rows])))
        output = args.out / 'audit_frame_copies_all.json'
        print(f'All-copies occluded mean: {audit["all_copies_occluded_mean"]:.3f}%', flush=True)
    else:
        audit.update(rows[0])
        output = args.out / 'audit_frame_copies_50.json'
    json_write(output, audit)
    print(f'Saved {output}', flush=True)


def run(args):
    if args.shutdown:
        check_shutdown_command(SHUTDOWN)
    if args.audit_frame_copies:
        audit_frame_copies(args)
    elif args.evaluate_all_copies:
        evaluate_all_copies(args)
    else:
        check_archive(args.data)
        data_sha256 = digest(args.data)
        config = read_config(args, data_sha256=data_sha256)
        reference_windows = None
        if args.preset in READOUT_PRESETS or args.preset == CTRGCN_24:
            baseline_args = SimpleNamespace(out=args.reference_run, data=args.data,
                                            device=args.device, batch_size=None)
            locked, locked_receipt, _, _ = load_completed_evaluation(baseline_args)
            reference_report = args.reference_run / 'results_all_copies'
            verify_all_copies_report(reference_report, locked_receipt)
            shared = dict(config, model=locked['model'], work_dir=locked['work_dir'])
            if args.preset == CTRGCN_24:
                if locked['model'] != 'model.ctrgcn_mamba.Model' or locked_receipt['epoch'] != 24:
                    raise ValueError('Expected the saved 24-epoch standard Mamba baseline as the reference.')
                locked = dict(locked, model_args={key: value for key, value in locked['model_args'].items()
                                                  if key not in MAMBA_MODEL_ARGS})
            else:
                shared['model_args'] = {key: value for key, value in config['model_args'].items()
                                        if key not in READOUT_PRESETS[args.preset]}
            locked['train_feeder_args']['data_path'] = str(args.data)
            if shared != locked:
                raise ValueError(f'Candidate training configuration differs from the saved reference: {args.reference_run}')
            reference_windows = reference_report / 'windows.npz'
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        receipt = train(config, data_sha256, revision, preset=args.preset)
        report = args.out / 'results'
        if not report.exists():
            if reference_windows is None:
                evaluate(config, receipt, report, preset=args.preset)
            else:
                evaluate(config, receipt, report, preset=args.preset,
                         mask_all_copies=True, reference_windows=reference_windows)
        saved = verify_report(report, receipt)
        if reference_windows is not None and saved['source_windows_sha256'] != digest(reference_windows):
            raise ValueError(f'Candidate evaluation used different baseline windows: {report}')
        outcome = 'Baseline fixed' if reference_windows is None else 'Candidate saved'
        print(f'{outcome}: {report / "baseline.json"}', flush=True)
    if args.shutdown:
        os.sync()
        print('Checkpoint and evaluation verified. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--reference-run', type=Path,
                        help='Matched baseline for an architecture comparison, or 18-epoch windows for clean-24 evaluation')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--batch-size', type=int, help='Override the training and evaluation batch size')
    presets = parser.add_mutually_exclusive_group()
    presets.add_argument('--one-hour', dest='preset', action='store_const', const='one-hour',
                         help='Train for 7 epochs and use one fixed mask seed per occlusion length')
    presets.add_argument('--clean-12', dest='preset', action='store_const', const='clean-12',
                         help='Train from scratch for 12 epochs and evaluate only clean Top-1')
    presets.add_argument('--clean-18', dest='preset', action='store_const', const='clean-18',
                         help='Train from scratch for 18 epochs and evaluate only clean Top-1')
    presets.add_argument('--clean-24', dest='preset', action='store_const', const='clean-24',
                         help='Train the standard baseline from scratch for 24 epochs and evaluate only clean Top-1')
    presets.add_argument('--ctrgcn-24', dest='preset', action='store_const', const=CTRGCN_24,
                         help='Train plain CTR-GCN for 24 epochs and evaluate all six matched occlusion conditions')
    presets.add_argument('--continue-clean-20', dest='preset', action='store_const', const='continue-clean-20',
                         help='Continue the saved clean-12 model through epoch 20 and evaluate clean Top-1')
    presets.add_argument('--rotate-clean-18', dest='preset', action='store_const', const='rotate-clean-18',
                         help='Fine-tune the saved clean-12 model with rotation for 6 epochs and evaluate clean Top-1')
    for preset in READOUT_PRESETS:
        epochs = 24 if preset in SEGMENT_24_PRESETS else 18
        presets.add_argument(f'--{preset}', dest='preset', action='store_const', const=preset,
                             help=f'Train this readout variant under the frozen clean-{epochs} recipe')
    parser.set_defaults(preset='standard')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke-only', action='store_true', help='Check CUDA forward/backward without training')
    mode.add_argument('--audit-frame-copies', nargs='?', const='50', choices=('50', 'all'),
                      help='Replay 50 frames (default) or all nonzero conditions, masking all repeated copies')
    mode.add_argument('--evaluate-all-copies', action='store_true',
                      help='Evaluate a saved checkpoint at all six lengths, masking all repeated copies')
    parser.add_argument('--shutdown', action='store_true', help='Power off only after verifying saved results')
    args = parser.parse_args()
    if not sys.platform.startswith('linux'):
        parser.error('Run this experiment in the Linux CUDA environment.')
    if args.device < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Device must be nonnegative and batch size must be positive.')
    if args.out is None:
        suffix = {'standard': '', 'one-hour': '_1h', 'clean-12': '_clean12', 'clean-18': '_clean18',
                  'clean-24': '_clean24',
                  'continue-clean-20': '_clean20_resume', 'rotate-clean-18': '_clean18_rotate'}
        suffix = suffix.get(args.preset, '_' + args.preset.replace('-', '_'))
        args.out = DEFAULT_OUT.with_name(DEFAULT_OUT.name + suffix)
        if args.preset == CTRGCN_24:
            args.out = DEFAULT_OUT.with_name('ctrgcn_frame300_clean24')
    if args.smoke_only:
        smoke(read_config(args))
        return
    args.data = args.data.resolve(strict=True)
    args.out = args.out.resolve()
    if args.preset == CTRGCN_24 and (args.evaluate_all_copies or args.audit_frame_copies):
        parser.error('--ctrgcn-24 evaluates all six matched conditions as part of the training command.')
    if args.preset in READOUT_PRESETS or args.preset == CTRGCN_24:
        default_reference = CLEAN24_OUT if args.preset in SEGMENT_24_PRESETS or args.preset == CTRGCN_24 else CLEAN18_OUT
        args.reference_run = (args.reference_run or default_reference).resolve(strict=True)
        if args.out == args.reference_run:
            parser.error('Use a separate output directory for the new model.')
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
