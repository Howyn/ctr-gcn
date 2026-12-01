"""Train and evaluate the fixed NTU60 X-Sub Joint frame-occlusion study."""

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'config/nturgbd-cross-subject/frame_occlusion_joint.yaml'
MODEL_CLASSES = {'stgcn': 'model.st_gcn_joint.Model', 'ctr': 'model.ctrgcn.Model',
                 'mamba': 'model.ctrgcn_mamba.Model'}
HISTORICAL_RUNS = {'ctr': 'ctrgcn_joint_fast128', 'mamba': 'ctrgcn_mamba_joint_fast128'}
SEEDS = (1, 2, 3)
FINAL_EPOCH = 65
RULES = ('standard', 'freeze', 'duration')
PAPER_RESULTS = (
    ('2s-AGCN', 'https://arxiv.org/html/2008.03791#S4', (88.5, 74.8, 60.8, 49.7, 38.2, 28.0)),
    ('MS-G3D', 'https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26',
     (87.3, 77.6, 65.7, 54.3, 41.9, 30.1)),
    ('3s RA-GCN', 'https://arxiv.org/html/2008.03791#S4', (87.3, 83.9, 76.4, 66.3, 53.2, 38.5)),
    ('3s PD-GCN', 'https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26',
     (87.5, 83.9, 76.6, 66.7, 53.9, 40.0)),
    ('SkeleFormer (JMSF)', 'https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26',
     (93.1, 85.0, 77.9, 67.9, 55.5, 41.7)),
)


def model_settings(settings, model):
    if model == 'stgcn':
        return {'num_class': 60, 'in_channels': 3, 'dropout': 0.5}
    return {key: value for key, value in settings.items()
            if model == 'mamba' or not key.startswith('mamba_')}


def run_directory(args, model, seed):
    return args.out / args.stage / f'{model}_s{seed}'


def final_checkpoint(directory):
    paths = sorted(directory.glob(f'runs-{FINAL_EPOCH}-*.pt'))
    if len(paths) != 1 or paths[0].stat().st_size == 0:
        raise FileNotFoundError(f'Expected one completed epoch-{FINAL_EPOCH} checkpoint in {directory}')
    return paths[0]


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def train(args, model, seed):
    import yaml

    directory = run_directory(args, model, seed)
    completed = directory / 'data.sha256'
    if completed.exists():
        final_checkpoint(directory)
        if completed.read_text(encoding='ascii').strip() != args.data_digest:
            raise ValueError(f'Data checksum differs from the completed run: {directory}')
        print(f'Reusing completed training: {directory}', flush=True)
        return
    directory.mkdir(parents=True, exist_ok=False)
    with CONFIG.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    config.update(work_dir=str(directory), model=MODEL_CLASSES[model], seed=seed,
                  device=[args.device], phase='train', train_final_only=True)
    config['model_args'] = model_settings(config['model_args'], model)
    split = 'development' if args.stage == 'development' else 'train'
    config['train_feeder_args'].update(split=split, data_path=str(args.data), joint_mask_prob=0.0)
    config['test_feeder_args'].update(data_path=str(args.data), p_interval=[1.0])
    launch = directory / 'launch.yaml'
    launch.write_text(yaml.safe_dump(config), encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'main.py'), '--config', str(launch)], cwd=ROOT, check=True)
    final_checkpoint(directory)
    completed.write_text(args.data_digest + '\n', encoding='ascii')


def historical_run(args, model, seed):
    import yaml

    directory = ROOT / 'work_dir/ntu60/xsub' / HISTORICAL_RUNS[model]
    checkpoint = final_checkpoint(directory)
    with (directory / 'config.yaml').open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    with CONFIG.open(encoding='utf-8') as stream:
        reference = yaml.safe_load(stream)
    expected = {key: reference[key] for key in ('feeder', 'num_epoch', 'optimizer', 'base_lr',
                'warm_up_epoch', 'step', 'lr_decay_rate', 'weight_decay', 'nesterov', 'batch_size',
                'amp', 'fast')}
    expected.update(model=MODEL_CLASSES[model], model_args=model_settings(reference['model_args'], model),
                    seed=seed, phase='train')
    differences = [key for key, value in expected.items() if config.get(key) != value]
    differences.extend(key for key in ('weights', 'start_epoch', 'prior_best_weights', 'ignore_weights',
                                       'respect_no_weight_decay') if config.get(key))

    training = config['train_feeder_args']
    if not training.get('data_path') or (ROOT / training['data_path']).resolve() != args.data:
        differences.append('train_feeder_args.data_path')
    differences.extend(f'train_feeder_args.{key}' for key, value in reference['train_feeder_args'].items()
                       if key != 'data_path' and training.get(key, False) != value)
    differences.extend(f'train_feeder_args.{key}' for key in ('random_choose', 'random_shift', 'random_move')
                       if training.get(key))
    if differences:
        raise ValueError(f'Historical run differs from the fixed training recipe in {directory}: '
                         + ', '.join(differences))
    return config, checkpoint


def study_run(args, model, seed):
    import yaml

    directory = run_directory(args, model, seed)
    checkpoint = final_checkpoint(directory)
    if (directory / 'data.sha256').read_text(encoding='ascii').strip() != args.data_digest:
        raise ValueError(f'Data checksum differs from the completed run: {directory}')
    with (directory / 'config.yaml').open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    training = config['train_feeder_args']
    expected_split = 'development' if args.stage == 'development' else 'train'
    if (config['model'] != MODEL_CLASSES[model] or config['seed'] != seed
            or config['num_epoch'] != FINAL_EPOCH or not config.get('train_final_only')
            or Path(training['data_path']).resolve() != args.data or training['split'] != expected_split
            or training.get('joint_mask_prob', 0) or training.get('bone') or training.get('vel')):
        raise ValueError(f'Checkpoint is outside the fixed study configuration: {directory}')
    return config, checkpoint


def load_run(args, model, seed, device):
    import torch

    read_run = historical_run if args.stage == 'historical' else study_run
    config, checkpoint = read_run(args, model, seed)
    module_name, class_name = config['model'].rsplit('.', 1)
    network = getattr(importlib.import_module(module_name), class_name)(**config['model_args'])
    network.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return network.to(device).eval(), checkpoint


def recovery_distances(mamba, clean_tokens, clean_input, damaged_scan, missing):
    import torch
    from model.mamba_frame_state import isolate_gap, prepare_scan, scan

    clean_scan = prepare_scan(mamba, clean_tokens)
    standard = scan(mamba, clean_scan, missing, 'standard')
    isolated = isolate_gap(clean_scan, damaged_scan, missing)
    time = torch.arange(missing.shape[-1], device=missing.device)
    end = torch.where(missing, time, -1).amax(dim=1)
    first = torch.where(missing, time, len(time)).amin(dim=1)
    active = clean_input.ne(0).any(dim=(1, 2, 3)).reshape(-1)
    # Count each tracked person with observed context before and after the gap.
    offsets = time[None, :] - end[:, None]
    eligible = active[:, None] & (first > 0)[:, None] & (end >= 0)[:, None]
    windows = [eligible & (offsets == offset) for offset in range(1, 5)]
    counts = torch.stack([window.sum() for window in windows])
    totals = []
    for rule in RULES:
        output = scan(mamba, isolated, missing, rule)
        distance = (output.float() - standard.float()).square().mean(-1).sqrt()
        totals.append(torch.stack([distance.masked_fill(~window, 0).sum() for window in windows]))
    return torch.stack(totals), counts


def evaluate_condition(networks, loader, count, device, collect_recovery):
    import torch
    from model.mamba_frame_state import check_standard_scan, prepare_scan, scan, token_mask

    hits = {key: torch.zeros((), dtype=torch.long, device=device) for key in networks}
    for model, seed in networks:
        if model == 'mamba':
            for rule in RULES[1:]:
                hits[f'mamba_{rule}', seed] = torch.zeros((), dtype=torch.long, device=device)
    rules = RULES if count else RULES[:1]
    total = 0
    recovery = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for data, targets, frames_missing, clean in loader:
            data = data.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            frames_missing = frames_missing.to(device, non_blocking=True)
            if collect_recovery:
                clean = clean.to(device, non_blocking=True)
            for (model, seed), network in networks.items():
                if model != 'mamba':
                    hits[model, seed] += (network(data).argmax(1) == targets).sum()
                    continue
                mamba = network.temporal_mamba
                tokens, people = network.temporal_tokens(data)
                clean_tokens = network.temporal_tokens(clean)[0] if collect_recovery else None
                mask = token_mask(frames_missing, tokens.shape[1], people)
                # Use the identical FP32 projection and scan for every state update rule.
                with torch.autocast('cuda', enabled=False):
                    normalized = network.temporal_norm(tokens.float())
                    inputs = prepare_scan(mamba, normalized)
                    outputs = {rule: scan(mamba, inputs, mask, rule) for rule in rules}
                    if count == 0 and total == 0:
                        check_standard_scan(mamba, normalized, outputs['standard'])
                        print(f'Mamba seed {seed}: FP32 scan agrees with upstream Mamba-1', flush=True)
                    if clean_tokens is not None:
                        clean_normalized = network.temporal_norm(clean_tokens.float())
                        sums, counts = recovery_distances(mamba, clean_normalized, clean, inputs, mask)
                        if seed in recovery:
                            sums, counts = sums + recovery[seed][0], counts + recovery[seed][1]
                        recovery[seed] = sums, counts
                for rule, output in outputs.items():
                    name = model if rule == 'standard' else f'{model}_{rule}'
                    logits = network.classify_tokens(tokens + output, people)
                    hits[name, seed] += (logits.argmax(1) == targets).sum()
            total += len(targets)
    if total != len(loader.dataset) or total == 0:
        raise RuntimeError('Evaluation did not cover the requested split')
    if count == 0:
        for model, seed in networks:
            if model == 'mamba':
                for rule in RULES[1:]:
                    hits[f'mamba_{rule}', seed] = hits[model, seed]
    return {key: 100 * hit.item() / total for key, hit in hits.items()}, recovery


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, frame_counts):
    import numpy as np

    per_seed = []
    for model, seed in sorted({(row['model'], row['train_seed']) for row in rows}):
        own = [row for row in rows if (row['model'], row['train_seed']) == (model, seed)]
        scores = {f'frames_{n}': np.mean([row['top1'] for row in own if row['frames'] == n])
                  for n in frame_counts}
        per_seed.append(dict(model=model, train_seed=seed, **scores,
                             occluded_mean=np.mean([scores[f'frames_{n}'] for n in frame_counts[1:]])))
    summary = []
    for model in sorted({row['model'] for row in per_seed}):
        own = [row for row in per_seed if row['model'] == model]
        entry = dict(model=model, training_seeds=len(own))
        for key in [f'frames_{n}' for n in frame_counts] + ['occluded_mean']:
            values = [row[key] for row in own]
            entry[f'{key}_mean'] = np.mean(values)
            entry[f'{key}_std'] = np.std(values, ddof=1) if len(values) > 1 else ''
        summary.append(entry)
    return per_seed, summary


def comparison_rows(summary, frame_counts):
    columns = [f'frames_{count}' for count in frame_counts]
    rows = [dict(model=model, origin='published; original preprocessing and model inputs', source=source,
                 **dict(zip(columns, scores)), occluded_mean=sum(scores[1:]) / len(scores[1:]))
            for model, source, scores in PAPER_RESULTS]
    for row in summary:
        rows.append(dict(model=row['model'], origin='matched Joint evaluation', source='summary.csv',
                         **{key: row[f'{key}_mean'] for key in columns + ['occluded_mean']}))
    return rows


def evaluate(args):
    import numpy as np
    import torch
    from feeders.feeder_ntu import Feeder
    from feeders.frame_occlusion import FRAME_COUNTS, MASK_SEEDS, FrameOcclusion, effective_lengths, make_windows

    device = torch.device('cuda', args.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    networks, checkpoints = {}, {}
    for model in args.models:
        for seed in args.seeds:
            key = model, seed
            networks[key], checkpoints[f'{model}_s{seed}'] = load_run(args, model, seed, device)

    split = 'validation' if args.stage == 'development' else 'test'
    feeder = Feeder(data_path=args.data, split=split, window_size=64, p_interval=[1.0])
    lengths = effective_lengths(feeder)
    windows = {(count, seed): make_windows(lengths, count, seed) for count in FRAME_COUNTS
               for seed in (MASK_SEEDS if count else (MASK_SEEDS[0],))}
    report = args.out / args.stage / args.report
    report.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(report / 'windows.npz', samples=feeder.sample_name, lengths=lengths,
                        **{f'frames_{count}_seed_{seed}': np.stack(pair, axis=1)
                           for (count, seed), pair in windows.items()})
    metadata = dict(stage=args.stage, data=str(args.data), data_sha256=args.data_digest, split=split,
                    samples=len(feeder), epoch=FINAL_EPOCH,
                    device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                    mamba_scan_precision='fp32' if 'mamba' in args.models else None,
                    checkpoints={key: str(path) for key, path in checkpoints.items()},
                    checkpoint_sha256={key: file_digest(path) for key, path in checkpoints.items()})
    (report / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    rows, recovery_rows = [], []
    for (count, seed), (starts, widths) in windows.items():
        collect = count == 30 and seed == MASK_SEEDS[0] and 'mamba' in args.models
        dataset = FrameOcclusion(feeder, lengths, starts, widths, include_clean=collect)
        loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False,
                                             num_workers=2, pin_memory=True)
        print(f'Evaluating {count} frames, mask seed {seed}', flush=True)
        accuracies, recovery = evaluate_condition(networks, loader, count, device, collect)
        for (model, train_seed), top1 in accuracies.items():
            rows.append(dict(model=model, train_seed=train_seed, frames=count,
                             mask_seed=seed if count else '', top1=top1))
        for train_seed, (sums, counts) in recovery.items():
            for rule, values in zip(RULES, sums.cpu().tolist()):
                for offset, (value, n) in enumerate(zip(values, counts.cpu().tolist()), start=1):
                    recovery_rows.append(dict(rule=rule, train_seed=train_seed, tokens_after_gap=offset,
                                              persons=n, rms_deviation=value / n if n else ''))
    per_seed, summary = summarize(rows, FRAME_COUNTS)
    write_csv(report / 'per_mask.csv', rows)
    write_csv(report / 'per_seed.csv', per_seed)
    write_csv(report / 'summary.csv', summary)
    if args.stage == 'formal':
        write_csv(report / 'paper_comparison.csv', comparison_rows(summary, FRAME_COUNTS))
    if recovery_rows:
        write_csv(report / 'scan_recovery.csv', recovery_rows)
    print(f'Results: {report}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'evaluate'))
    parser.add_argument('--stage', choices=('development', 'formal', 'historical'), required=True)
    parser.add_argument('--models', nargs='+', choices=MODEL_CLASSES)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--out', type=Path, default=ROOT / 'work_dir/ntu60/xsub/frame_protocol')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--report', default='results', help='Unused directory name for an evaluation report')
    args = parser.parse_args()
    default_models = {'development': ('mamba',), 'formal': MODEL_CLASSES, 'historical': HISTORICAL_RUNS}
    args.models = tuple(dict.fromkeys(args.models or default_models[args.stage]))
    args.seeds = tuple(dict.fromkeys(args.seeds or (SEEDS if args.stage == 'formal' else (1,))))
    if args.stage == 'historical' and (args.action != 'evaluate' or args.seeds != (1,)
                                       or not set(args.models) <= HISTORICAL_RUNS.keys()):
        parser.error('The historical stage only evaluates seed-1 CTR-GCN and standard Mamba checkpoints')
    args.data = args.data.resolve(strict=True)
    args.out = args.out.resolve()
    if args.report in ('', '.', '..') or Path(args.report).name != args.report:
        parser.error('--report must be a new directory name')
    args.data_digest = file_digest(args.data)
    if args.action == 'train':
        for model in args.models:
            for seed in args.seeds:
                train(args, model, seed)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
