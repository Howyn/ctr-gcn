"""Supplement the archived frame300_parallel30 study without changing its artifacts."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import visible_evidence_features, window_starts
from model.ctrgcn_mamba_gap_repair import (
    BidirectionalGapRepair, branch_inputs, classify_branch, token_fraction,
)
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.frame300_paper_metrics import COUNTS, MODELS, report
from tools.run_frame300_baseline import SHUTDOWN, configured_feeder, json_write, load_evaluation_model
from tools.run_frame300_gap_repair import RepairTrainingPairs, train as train_repair
from tools.run_frame300_parallel15 import backbone_config, checked_test
from tools.run_frame300_parallel30 import experiments, read_csv
from tools.run_frame_occlusion import write_csv


NAME = 'frame300_paper_controls'
TRAIN_SEED, MASK_SEED = 1, 2026
FT_LR = 1e-4
REPLAY_PP = 0.10
SAVED = dict(ctrgcn_li='ctrgcn_interp', parallel_li='parallel_mamba_interp',
             gfc='bidirectional_repair', full='bidirectional_repair_visible_evidence')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Checksum mismatch: {path}')


def destination(job):
    return job.out.with_name(NAME)


def inspect(job):
    """Require only the original final weights, data and core tables, not extra epochs."""
    root = job.out
    print(f'Checking {job.split_name} source files and dataset.', flush=True)
    suite = read(root / 'suite.json')
    if (suite['split'] != job.split_name or suite['backbone_epochs'] != 30
            or suite['mask_policy'] != 'all_copies' or suite['mask_seed'] != MASK_SEED
            or suite['frame_counts'] != [0, *COUNTS] or suite['lr_steps'] != [18, 26]
            or suite['warm_up_epoch'] != 2 or suite['batch_size'] != 32):
        raise ValueError(f'Unexpected archived protocol: {root}')
    for file in ('windows.npz', 'summary.csv', 'comparison.csv'):
        check_hash(root / file, suite['artifacts'][file])
    window_hash = suite['artifacts']['windows.npz']
    if window_hash != suite['source_windows_sha256']:
        raise ValueError('Inconsistent window provenance')
    paths = {}
    for key in ('ctrgcn', 'parallel_mamba'):
        meta = suite['backbones'][key]
        checkpoint = root / key / 'train' / Path(meta['checkpoint']).name
        if (meta['epoch'] != 30 or meta['training_seed'] != TRAIN_SEED
                or meta['source_windows_sha256'] != window_hash or meta['git_commit'] != suite['git_commit']
                or meta['samples'] != job.split_sizes['test'] or meta['mask_policy'] != 'all_copies'):
            raise ValueError(f'Wrong 30-epoch model: {key}')
        check_hash(checkpoint, meta['checkpoint_sha256'])
        paths[key] = checkpoint
    for key in ('gap_repair', 'visible_evidence'):
        saved = suite[key]
        settings = saved['settings']
        if (settings['train_seed'] != TRAIN_SEED or settings['epochs'] != 2
                or settings['source_windows_sha256'] != window_hash
                or settings['backbone']['checkpoint_sha256']
                != suite['backbones']['parallel_mamba']['checkpoint_sha256']):
            raise ValueError(f'Unmatched branch: {key}')
        paths[key] = root / key / 'weights.pt'
        check_hash(paths[key], saved['sha256'])
    if (suite['gap_repair']['settings']['direction'] != 'bidirectional'
            or suite['visible_evidence']['settings']['gap_repair_sha256'] != suite['gap_repair']['sha256']):
        raise ValueError('Wrong repair / visible evidence pair')
    data_sha = digest(job.data, show_progress=True)
    if any(suite['backbones'][k]['data_sha256'] != data_sha for k in ('ctrgcn', 'parallel_mamba')):
        raise ValueError(f'Dataset changed: {job.data}')
    return paths, dict(suite_sha256=digest(root / 'suite.json'), data_sha256=data_sha,
                       source_revision=suite['git_commit'], windows_sha256=window_hash)


def bind(job, source, revision):
    out = destination(job)
    out.mkdir(exist_ok=True)
    settings = dict(source=source, revision=revision, split=job.split_name, mask_seed=MASK_SEED,
                    seed=TRAIN_SEED, frames=[0, *COUNTS], bootstrap=2000, replay_tolerance_pp=REPLAY_PP,
                    ft=dict(optimizer='AdamW', lr=FT_LR, weight_decay=0.01, reset_after=2,
                            window_epochs=[1, 2, 1, 2], active_loss_only=[False, False, True, True]),
                    forward=dict(epochs=2, lr=3e-4, weight_decay=0.01, use_reverse=False),
                    batch_size=32, torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(job.device))
    path = out / 'settings.json'
    if path.exists():
        prev = read(path)
        if any(prev.get(k) != v for k, v in settings.items() if k != 'gpu'):
            raise ValueError(f'Different experiment already exists: {out}')
    elif any(out.iterdir()):
        raise ValueError(f'Unrecognized directory: {out}')
    else:
        json_write(path, settings)
    return out


def save_state(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)
    json_write(path.with_suffix('.json'), dict(sha256=digest(path)))


def reusable(path):
    record = path.with_suffix('.json')
    if not record.exists():
        return False
    check_hash(path, read(record)['sha256'])
    return True


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.eval().requires_grad_(False)


class FinetunePairs(RepairTrainingPairs):
    def __getitem__(self, i):
        raw = self.feeder.raw_sample(i)
        data, _, _, gate = visible_evidence_features(raw, self.starts[i], self.counts[i])
        return data, int(self.feeder.label[i]), bool(gate > 0)


def finetune(model, feeder, config, device, out):
    """Match the two original two-epoch exposure schedules; no extra heads or feature targets."""
    pairs = FinetunePairs(feeder)
    model.requires_grad_(True).train()
    history = []
    for epoch in range(1, 5):
        path = out / f'ft_epoch{epoch}.pt'
        if epoch in (1, 3):
            optimizer = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=0.01)
            scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
            generator = torch.Generator().manual_seed(TRAIN_SEED)
        if reusable(path):
            saved = torch.load(path, weights_only=True, map_location='cpu')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scaler.load_state_dict(saved['scaler'])
            generator.set_state(saved['generator'])
            history.append(saved['stats'])
            del saved
            print(f'Restored {path}', flush=True)
            continue
        start = time.monotonic()
        pairs.set_epoch(TRAIN_SEED, 1 + (epoch - 1) % 2)
        loader = DataLoader(pairs, batch_size=config['batch_size'], shuffle=True, pin_memory=device.type == 'cuda',
                            num_workers=0, generator=generator)
        supervised = steps = 0
        for step, (data, target, active) in enumerate(loader, 1):
            if epoch <= 2:
                active = torch.ones_like(active)
            # As in the archived VSM phase, all inputs are forwarded, CE is masked.
            supervised += int(active.sum())
            data, target, active = (x.to(device, non_blocking=True) for x in (data, target, active))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=config['amp']):
                logits = model(data)
                losses = F.cross_entropy(logits, target, reduction='none')
                loss = (losses * active).sum() / active.sum().clamp_min(1)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Nonfinite fine-tuning loss at {epoch}/{step}')
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            steps += int(scaler.get_scale() >= old_scale)
            if step == 1 or step % 200 == 0 or step == len(loader):
                print(f'FT {epoch}/4 {step}/{len(loader)}, loss {loss.item():.4f}, '
                      f'elapsed {time.monotonic() - start:.1f}s', flush=True)
        if not supervised or not steps:
            raise RuntimeError('No supervised fine-tuning updates')
        stats = dict(epoch=epoch, samples=len(pairs), supervised=supervised, batches=len(loader),
                     optimizer_steps=steps, seconds=round(time.monotonic() - start, 2),
                     parameters=sum(p.numel() for p in model.parameters()))
        save_state(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                              scaler=scaler.state_dict(), generator=generator.get_state(), stats=stats))
        history.append(stats)
    write_csv(out / 'finetune.csv', history)
    save_state(out / 'finetune.pt', model.state_dict())


def train_controls(job, paths, out, config):
    forward_path = out / 'forward.pt'
    tune_path = out / 'finetune.pt'
    train = None
    for path in (tune_path, forward_path):
        if reusable(path):
            print(f'Reusing {path}', flush=True)
            continue
        if train is None:
            train = configured_feeder(config, 'train')
            if train.split != 'train' or len(train) != job.split_sizes['train']:
                raise ValueError('Unexpected train split')
        torch.manual_seed(TRAIN_SEED)
        model, device = load_evaluation_model(config, paths['parallel_mamba'])
        if path == tune_path:
            print(f'{job.split_name}: four epochs of full-network LI fine-tuning.', flush=True)
            finetune(model, train, config, device, out)
        else:
            print(f'{job.split_name}: two epochs of forward GFC, frozen backbone.', flush=True)
            model.requires_grad_(False)
            repair = BidirectionalGapRepair(model.temporal_branch, use_reverse=False)
            train_repair(model, repair, RepairTrainingPairs(train), config, device)
            save_state(path, repair.state_dict())
        del model
        torch.cuda.empty_cache()

def lengths(test):
    result = np.empty(len(test), dtype=np.int32)
    for i in range(len(test)):
        frames = np.flatnonzero(np.any(test.raw_sample(i) != 0, axis=(0, 2, 3)))
        if not frames.size:
            raise ValueError(f'Empty sequence {i}')
        result[i] = frames[-1] + 1
    return result


def original_starts(length, count):
    starts = np.full(len(length), -1, dtype=np.int32)
    eligible = length > count
    rng = np.random.default_rng(np.random.SeedSequence([MASK_SEED, count]))
    starts[eligible] = rng.integers(0, length[eligible] - count + 1)
    return starts


class Cases(Dataset):
    def __init__(self, test, starts, count, original):
        self.test, self.starts, self.count, self.original = test, starts, count, original
        self.indices = np.flatnonzero(starts >= 0)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        values = visible_evidence_features(self.test.raw_sample(i), self.starts[i], self.count,
                                           original_window=self.original)
        return (i, *values)


def load_models(job, paths, config, out=None):
    parallel, device = load_evaluation_model(config, paths['parallel_mamba'])
    pure, _ = load_evaluation_model(backbone_config(job, 'ctrgcn'), paths['ctrgcn'])
    gfc = load_weights(BidirectionalGapRepair(parallel.temporal_branch), paths['gap_repair'])
    vsm = load_weights(VisibleEvidence(parallel.num_point, parallel.num_class).to(device),
                       paths['visible_evidence'])
    if out is None:
        # Source validation only. The controls are loaded after training.
        return device, (parallel, pure, gfc, vsm, None, None)
    forward = load_weights(BidirectionalGapRepair(parallel.temporal_branch, use_reverse=False),
                           out / 'forward.pt')
    ft, _ = load_evaluation_model(config, out / 'finetune.pt')
    return device, (parallel, pure, gfc, vsm, forward, ft)


def infer(models, batch):
    model, pure, gfc, vsm, forward, ft = models
    data, repaired, observed, gate = batch
    backbone, tokens, features = branch_inputs(model, data)
    weight = token_fraction(repaired, tokens)

    def classify(x):
        return classify_branch(model, backbone, x, data.shape[-1])

    main = classify(gfc(tokens, features, weight))
    delta = vsm(data, observed).float()
    predictions = dict(ctrgcn_li=pure(data).float(), parallel_li=classify(features), gfc=main,
                       full=main + gate[:, None] * delta,
                       only_unfillable=main + (gate == 1)[:, None] * delta,
                       any_unfilled=main + (gate > 0)[:, None] * delta)
    if forward is not None:
        predictions.update(forward=classify(forward(tokens, features, weight)), finetune=ft(data).float())
    if not torch.isfinite(torch.stack(list(predictions.values()))).all().item():
        raise RuntimeError('Non-finite inference')
    return {k: v.argmax(dim=1).cpu().numpy() for k, v in predictions.items()}, main, delta


def checked_split(job, config):
    test, windows = checked_test(config, job.out / 'windows.npz', test_samples=job.split_sizes['test'])
    for count, starts in windows.items():
        np.testing.assert_array_equal(starts, window_starts(len(test), count, MASK_SEED))
    return test, windows


def preflight(job, paths, config):
    test, windows = checked_split(job, config)
    device, models = load_models(job, paths, config)
    sample = Cases(test, windows[50], 50, False)
    _, *batch = next(iter(DataLoader(sample, batch_size=32)))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        infer(models, [x.to(device) for x in batch])
    print(f'{job.split_name}: original windows, sample order and CUDA replay batch OK.', flush=True)


def evaluate(dataset, length, models, config, device, path):
    indices = dataset.indices
    n = len(length)
    if not len(indices):
        raise ValueError('Empty evaluation subset')
    classes = config['model_args']['num_class']
    record = dict(start=dataset.starts, length=length, label=np.asarray(dataset.test.label),
                  group=np.full(n, -1, np.int8), gate=np.full(n, -1, np.float32),
                  main=np.zeros((n, classes), np.float32), delta=np.zeros((n, classes), np.float32))
    record.update({k: np.full(n, -1, np.int16) for k in MODELS})
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        pin_memory=device.type == 'cuda', num_workers=config['num_worker'])
    total = 0
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=config['amp']):
        for i, data, repaired, observed, gate in loader:
            ids = i.numpy()
            np.testing.assert_array_equal(ids, indices[total:total + len(ids)])
            visible = observed.any(dim=(1, 2)).numpy()
            alpha = gate.numpy()
            if not np.isin(alpha, [0, 0.5, 1]).all():
                raise ValueError('Unexpected gate under single-window masking')
            group = np.where(~visible, 3, np.where(alpha == 1, 2, np.where(alpha > 0, 1, 0)))
            np.testing.assert_array_equal(group == 2, (alpha > 0) & ~repaired.any(dim=(1, 2)).numpy())
            record['gate'][ids], record['group'][ids] = alpha, group
            pred, main, delta = infer(models, [x.to(device, non_blocking=True)
                                               for x in (data, repaired, observed, gate)])
            for k, choices in pred.items():
                record[k][ids] = choices
            record['main'][ids] = main.float().cpu().numpy()
            record['delta'][ids] = delta.cpu().numpy()
            total += len(ids)
            if total % 12800 == 0 or total == len(indices):
                print(f'  {path.stem}: {total}/{len(indices)}', flush=True)
    if total != len(indices):
        raise ValueError('Incomplete evaluation')
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f, **record)
    path.with_suffix('.tmp').replace(path)
    json_write(path.with_suffix('.json'), dict(sha256=digest(path)))


def load_case(path, test, starts, length, count, classes):
    with np.load(path, allow_pickle=False) as z:
        for name, expected in [('start', starts), ('label', test.label), ('length', length)]:
            np.testing.assert_array_equal(z[name], expected)
        rec = {key: z[key] for key in (*MODELS, 'start', 'label', 'length', 'group', 'gate')}
        valid = starts >= 0
        for name in MODELS:
            if not np.all((rec[name][valid] >= 0) & (rec[name][valid] < classes)):
                raise ValueError(f'Invalid prediction in {path} for {name}')
        for key in ('main', 'delta'):
            scores = z[key]
            if scores.shape != (len(test), classes) or not np.isfinite(scores).all():
                raise ValueError(f'Invalid {key} scores: {path}')
        no_gate = valid & (rec['gate'] == 0)
        np.testing.assert_array_equal(rec['gfc'][no_gate], rec['full'][no_gate])
        no_repair = valid & np.isin(rec['group'], [2, 3])
        if not count:
            no_repair = valid
            if np.any(rec['gate']):
                raise ValueError('Unexpected active gate at zero frames')
        for key in ('gfc', 'forward'):
            np.testing.assert_array_equal(rec['parallel_li'][no_repair], rec[key][no_repair])
    return rec


def evaluate_controls(job, paths, config, out):
    test, windows = checked_split(job, config)
    length = lengths(test)
    device, models = load_models(job, paths, config, out)
    records, replay, files = {}, [], []
    scores = {r['model']: r for r in read_csv(job.out / 'summary.csv')}
    for count in (0, 30, 50, 10, 20, 40):
        for mode in (('aligned', 'original') if count else ('aligned',)):
            original = mode == 'original'
            starts = original_starts(length, count) if original else windows[count]
            path = out / f'{mode}_{count}.npz'
            if not reusable(path):
                evaluate(Cases(test, starts, count, original), length, models, config, device, path)
            row = load_case(path, test, starts, length, count, models[0].num_class)
            records[mode, count] = row
            files.append(path.name)
            valid = starts >= 0
            print(f"{job.split_name} {mode} {count}: " + ' '.join(
                f"{k}={100 * (row[k][valid] == row['label'][valid]).mean():.3f}%" for k in MODELS), flush=True)
            if not original:
                for name, saved_key in SAVED.items():
                    actual = 100 * (row[name] == row['label']).mean()
                    expected = float(scores[saved_key][f'frames_{count}'])
                    replay.append(dict(frames=count, model=name, archived=expected, replay=actual,
                                       delta_pp=actual - expected))
                    if not np.isfinite(expected) or abs(actual - expected) > REPLAY_PP:
                        raise ValueError(f'Archive replay exceeds {REPLAY_PP} pp: {replay[-1]}')
    write_csv(out / 'replay.csv', replay)
    print('Computing paired 95% intervals over sequence IDs.', flush=True)
    return files + ['replay.csv'] + report(out, records)


def verify_finished(out, receipt):
    hashes = receipt['sha256']
    required = {'summary.csv', 'by_frame.csv', 'paired.csv', 'paired_mean.csv', 'groups.csv',
                'positions.csv', 'replay.csv', 'settings.json', 'finetune.csv', 'finetune.pt', 'forward.pt',
                'aligned_0.npz', *(f'{mode}_{d}.npz' for d in COUNTS for mode in ('aligned', 'original'))}
    if set(hashes) != required:
        raise ValueError(f'Incomplete completion record in {out}')
    for file, expected in hashes.items():
        check_hash(out / file, expected)
    rows = read_csv(out / 'summary.csv')
    expected = [(p, name) for p in ('aligned', 'aligned_matched', 'original') for name in MODELS]
    if [(row['protocol'], row['model']) for row in rows] != expected:
        raise ValueError('Incomplete summary')
    for row in rows:
        values = [float(row[f'frames_{n}']) for n in (0, *COUNTS)]
        if not all(0 <= x <= 100 for x in values) or not np.isclose(np.mean(values[1:]), float(row['occluded_mean'])):
            raise ValueError(f'Invalid summary: {row}')
    if len(read_csv(out / 'paired_mean.csv')) != 27 or len(read_csv(out / 'replay.csv')) != 24:
        raise ValueError('Missing contrasts or replay')


def run(jobs, shutdown):
    complete = ROOT / 'work_dir' / f'{NAME}_both.json'
    if complete.exists():
        print(f'Already completed: {complete}. No shutdown.')
        return
    if shutdown:
        check_shutdown_command(SHUTDOWN)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    pending = []
    for job in jobs:
        paths, source = inspect(job)
        out = bind(job, source, revision)
        config = backbone_config(job, 'parallel_mamba')
        if not (out / 'verified.json').exists():
            preflight(job, paths, config)
            gc.collect()
            torch.cuda.empty_cache()
            pending.append((job, paths, out, config))
    for job, paths, out, config in pending:
        print(f'Starting {job.split_name}. Outputs: {out}', flush=True)
        train_controls(job, paths, out, config)
        gc.collect()
        torch.cuda.empty_cache()
        files = evaluate_controls(job, paths, config, out)
        files += ['settings.json', 'finetune.csv', 'finetune.pt', 'forward.pt']
        json_write(out / 'verified.json', dict(sha256={f: digest(out / f) for f in files}))
        print(f'Recorded {job.split_name}: {out / "summary.csv"}', flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    results = {}
    for job in jobs:
        out = destination(job)
        verify_finished(out, read(out / 'verified.json'))
        results[job.split_name] = dict(verified_sha256=digest(out / 'verified.json'),
                                       summary=read_csv(out / 'summary.csv'))
    if set(results) != {'NTU60 X-Sub', 'NTU120 X-Set'}:
        raise ValueError('Both datasets are required')
    json_write(complete, results)
    if read(complete) != results:
        raise ValueError('Combined report verification failed')
    print(f'Both studies verified: {complete}', flush=True)
    if shutdown:
        os.sync()
        print('All controls saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    work = ROOT / 'work_dir'
    with (work / f'{NAME}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(list(experiments(args.device)), args.shutdown)


if __name__ == '__main__':
    main()
