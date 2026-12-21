"""Fit only the multiscale visible-evidence residual on a saved 30-epoch run."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import (
    FRAME_COUNTS, MASK_SEEDS, OCCLUSION_PREFIX, frame_features, visible_evidence_features, window_starts,
)
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair
from model.ctrgcn_multiscale_evidence import MultiscaleEvidence
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools.autodl_shutdown import digest
from tools.run_frame300_baseline import configured_feeder, json_write, load_evaluation_model
from tools.run_frame300_parallel15 import backbone_config, fitted_branch
from tools.run_frame300_parallel30 import experiments, read_csv
from tools.run_frame300_visible_evidence import MODELS, TestEvidence, repair_logits
from tools.run_frame_occlusion import write_csv


EPOCHS, LR, TEMPERATURE, KD_WEIGHT = 4, 0.001, 2., 0.25
NEW = 'bidirectional_repair_visible_evidence_multiscale'
UPGRADE = NEW + '_v2'
UPGRADE_EPOCHS, UPGRADE_LR = 2, 1e-4
SEED = MASK_SEEDS[0]


class ActivePairs(IterableDataset):
    """Filter on CPU before batching. Each epoch draws new masks on the train split."""
    def __init__(self, feeder, seed, epoch, probabilities=None):
        if feeder.split != 'train':
            raise ValueError('Distillation requires training data only.')
        self.feeder, self.seed, self.epoch = feeder, seed, epoch
        self.probabilities = probabilities

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        counts = rng.choice(FRAME_COUNTS[1:], size=len(self.feeder), p=self.probabilities)
        starts = rng.integers(0, OCCLUSION_PREFIX - counts + 1)
        order = rng.permutation(len(self.feeder))
        worker = torch.utils.data.get_worker_info()
        if worker is not None:
            order = order[worker.id::worker.num_workers]
        for i in order:
            raw = self.feeder.raw_sample(i)
            data, repaired, observed, gate = visible_evidence_features(raw, starts[i], counts[i])
            if gate > 0 and observed.any():
                yield data, int(self.feeder.label[i]), repaired, observed, gate, frame_features(raw)


def old_logits(frozen, data, repaired, observed, gate, clean=False):
    model, repair, auxiliary = frozen
    base = model(data) if clean else repair_logits(model, repair, data, repaired)
    return base.float(), base.float() + gate[:, None] * auxiliary(data, observed).float()


def distill_loss(candidate, target, teacher):
    soft = F.kl_div(F.log_softmax(candidate / TEMPERATURE, dim=1),
                    F.softmax(teacher.float() / TEMPERATURE, dim=1), reduction='batchmean')
    return (1 - KD_WEIGHT) * F.cross_entropy(candidate, target) + KD_WEIGHT * TEMPERATURE ** 2 * soft


def fit(frozen, module, config, device, train_size, *, prior=None):
    train = configured_feeder(config, 'train')
    if len(train) != train_size:
        raise ValueError('Unexpected training set size.')
    epochs, lr, min_lr = (EPOCHS, LR, 1e-4) if prior is None else (UPGRADE_EPOCHS, UPGRADE_LR, 2e-5)
    optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=min_lr)
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
    module.train()
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        pairs = (ActivePairs(train, config['seed'], epoch) if prior is None else
                 ActivePairs(train, config['seed'], EPOCHS + epoch, (.12, .12, .20, .28, .28)))
        # One paired batch is ~33 MiB, so avoid a queue of multiple prefetched batches.
        workers = min(1, config['num_worker'])
        loader = DataLoader(pairs, batch_size=config['batch_size'], num_workers=workers,
                            prefetch_factor=1 if workers else None, pin_memory=device.type == 'cuda')
        seen = 0
        print(f'Multiscale epoch {epoch}/{epochs}, LR {scheduler.get_last_lr()[0]:.6f}', flush=True)
        for step, batch in enumerate(loader, 1):
            data, target, repaired, observed, gate, clean = (x.to(device, non_blocking=True) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
                with torch.no_grad():
                    _, old = old_logits(frozen, data, repaired, observed, gate)
                    teacher = frozen[0](clean)
                    if prior is not None:
                        prior_logits = old + gate[:, None] * prior(data, observed).float()
                candidate = old + gate[:, None] * module(data, observed).float()
                loss = distill_loss(candidate, target, teacher)
                if prior is not None:
                    # Preserve the previous model's predictions on the same masked input.
                    loss += 0.25 * TEMPERATURE ** 2 * F.kl_div(
                        F.log_softmax(candidate / TEMPERATURE, dim=1),
                        F.softmax(prior_logits / TEMPERATURE, dim=1), reduction='batchmean')
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite residual loss.')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            seen += len(target)
            if step == 1 or step % 100 == 0:
                print(f'  {seen} active samples, loss {loss.item():.4f}', flush=True)
        if not seen or not module.classifier.weight.count_nonzero().item():
            raise RuntimeError('No effective residual updates.')
        print(f'  Finished {seen}/{train_size} active samples in {time.monotonic()-started:.1f}s.', flush=True)
        scheduler.step()


@torch.inference_mode()
def evaluate(frozen, module, dataset, config, device, *, prior=None):
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        num_workers=config['num_worker'], pin_memory=device.type == 'cuda')
    counts = torch.zeros(10, dtype=torch.long, device=device)
    total = 0
    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, batch in enumerate(loader, 1):
            data, target, repaired, observed, gate = (x.to(device, non_blocking=True) for x in batch)
            base, old = old_logits(frozen, data, repaired, observed, gate, clean=dataset.count == 0)
            active = gate > 0
            candidate = old + gate[:, None] * module(data, observed).float()
            if not torch.isfinite(candidate).all() or not torch.equal(old[~active], candidate[~active]):
                raise RuntimeError('Invalid output or modification outside the gate.')
            a, b, c = (score.argmax(1) == target for score in (base, old, candidate))
            counts[:7] += torch.stack((a.sum(), b.sum(), c.sum(), (~b & c).sum(), (b & ~c).sum(),
                                       active.sum(), (~observed.any(dim=(1, 2))).sum()))
            if prior is not None:
                previous = old + gate[:, None] * prior(data, observed).float()
                p = previous.argmax(1) == target
                counts[7:] += torch.stack((p.sum(), (~p & c).sum(), (p & ~c).sum()))
            total += len(target)
            if step % 300 == 0:
                print(f'  {total}/{len(dataset)}', flush=True)
    base, old, new, fixed, broken, active, empty, previous, gain, loss = counts.tolist()
    if total != len(dataset) or new - old != fixed - broken or (not dataset.count and (active or fixed or broken)):
        raise RuntimeError('Incomplete or inconsistent paired evaluation.')
    row = dict(samples=total, repair_top1=100*base/total, old_top1=100*old/total, new_top1=100*new/total,
               delta_pp=100*(new-old)/total, fixed=fixed, broken=broken, active=active, fully_hidden=empty)
    if prior is not None:
        if new - previous != gain - loss or (not dataset.count and (gain or loss)):
            raise ValueError('Inconsistent paired improvement')
        row.update(prior_top1=100*previous/total, vs_v1_pp=100*(gain-loss)/total,
                   vs_v1_fixed=gain, vs_v1_broken=loss)
    return row


def load_source(job):
    import yaml

    root = job.out
    suite = json.loads((root / 'suite.json').read_text(encoding='utf-8'))
    saved = suite['backbones']['parallel_mamba']
    stage = root / 'parallel_mamba/train'
    checkpoint = stage / Path(saved['checkpoint']).name
    config = backbone_config(job, 'parallel_mamba')
    launch = yaml.safe_load((stage / 'launch.yaml').read_text(encoding='utf-8'))
    launch['device'] = config['device']
    if (suite['split'] != job.split_name or suite['mask_policy'] != 'all_copies' or suite['mask_seed'] != SEED
            or saved['epoch'] != 30 or launch != config or tuple(suite['frame_counts']) != FRAME_COUNTS
            or suite['visible_evidence']['settings']['gap_repair_sha256'] != suite['gap_repair']['sha256']):
        raise ValueError('Unexpected split, mask, model or branch settings.')
    print(f'Checking saved inputs for {job.split_name}.', flush=True)
    for path, expected in ((job.data, saved['data_sha256']), (checkpoint, saved['checkpoint_sha256']),
                           (stage / 'launch.yaml', saved['launch_config_sha256']),
                           (root / 'windows.npz', suite['artifacts']['windows.npz']),
                           (root / 'comparison.csv', suite['artifacts']['comparison.csv'])):
        if digest(path) != expected:
            raise ValueError(f'Changed input: {path}')
    model, device = load_evaluation_model(config, checkpoint)
    model.requires_grad_(False)
    repair = BidirectionalGapRepair(model.temporal_branch)
    old = VisibleEvidence(model.num_point, model.num_class).to(device)
    for name, branch in (('gap_repair', repair), ('visible_evidence', old)):
        path = root / name / 'weights.pt'
        if (digest(path) != suite[name]['sha256']
                or suite[name]['settings']['backbone']['checkpoint_sha256'] != saved['checkpoint_sha256']):
            raise ValueError(f'Wrong source weights: {path}')
        branch.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
        branch.eval().requires_grad_(False)
    return config, (model, repair, old), device, suite


def upgrade_folder(job, continuation_seed):
    name = 'multiscale_v2' if continuation_seed == 1 else f'multiscale_v2_train{continuation_seed}'
    return job.out / name


def run(job, replicate, *, upgrade=False, continuation_seed=1):
    v1 = job.out / 'multiscale_v1'
    out = upgrade_folder(job, continuation_seed) if upgrade else v1
    config, frozen, device, suite = load_source(job)
    base_seed = config['seed']
    if upgrade:
        config = dict(config, seed=continuation_seed)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    settings = dict(git_commit=revision, suite_sha256=digest(job.out / 'suite.json'), split=job.split_name,
                    epochs=EPOCHS, lr=LR, kd_weight=KD_WEIGHT, temperature=TEMPERATURE, seed=config['seed'])
    torch.manual_seed(config['seed'])
    module = MultiscaleEvidence(config['model_args']['num_class']).to(device)
    prior = None
    if upgrade:
        previous = json.loads((v1 / 'completed.json').read_text(encoding='utf-8'))
        weight = v1 / 'weights.pt'
        if (previous['settings']['suite_sha256'] != settings['suite_sha256']
                or previous['settings']['split'] != job.split_name
                or digest(weight) != previous['sha256']):
            raise ValueError('The archived multiscale weights do not match this experiment')
        module.load_state_dict(torch.load(weight, weights_only=True, map_location='cpu'), strict=True)
        prior = deepcopy(module).eval().requires_grad_(False)
        settings.update(epochs=UPGRADE_EPOCHS, lr=UPGRADE_LR, source_v1_sha256=previous['sha256'],
                        extra_kd_weight=0.25, mask_probabilities=[.12, .12, .20, .28, .28])
    if replicate and not (out / 'completed.json').exists():
        raise RuntimeError('Run the main experiment before replication.')
    receipt_path = out / 'completed.json'
    if receipt_path.is_file():
        saved = json.loads(receipt_path.read_text(encoding='utf-8'))
        # Record when the weights were trained even when evaluating from a newer commit.
        settings['git_commit'] = saved['settings']['git_commit']
    module, receipt = fitted_branch(out, module, settings,
                                    lambda: fit(frozen, module, config, device, job.split_sizes['train'],
                                                **({'prior': prior} if upgrade else {})))
    test = configured_feeder(config, 'test')
    if test.split != 'test' or len(test) != job.split_sizes['test']:
        raise ValueError('Wrong test split.')
    source = job.out / 'visible_evidence_replication' if replicate else job.out
    if replicate:
        metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
        if (metadata['source']['visible_evidence'] != suite['visible_evidence']
                or metadata['source']['gap_repair'] != suite['gap_repair']
                or any(digest(source / n) != metadata['artifacts'][n] for n in ('windows.npz', 'comparison.csv'))):
            raise ValueError('Replication inputs changed.')
    reference = {(int(r['mask_seed'] or SEED), int(r['frames'])): r for r in read_csv(source / 'comparison.csv')}
    window_hash = digest(source / 'windows.npz')
    v1_reference = {}
    if upgrade and not replicate:
        prior_report = v1 / f'seed{SEED}'
        meta = json.loads((prior_report / 'metadata.json').read_text(encoding='utf-8'))
        prior_csv = prior_report / 'comparison.csv'
        if (meta['training']['sha256'] != settings['source_v1_sha256'] or meta['mask_seed'] != SEED
                or digest(prior_csv) != meta['artifacts']['comparison.csv']):
            raise ValueError('The archived multiscale scores do not match the source weights')
        v1_reference = {int(r['frames']): float(r['new_top1']) for r in read_csv(prior_csv)}
        if set(v1_reference) != set(FRAME_COUNTS):
            raise ValueError('Incomplete archived multiscale evaluation')
    with np.load(source / 'windows.npz', allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], test.sample_name)
        for seed in MASK_SEEDS[1:] if replicate else (SEED,):
            report = out / f'seed{seed}'
            report.mkdir(exist_ok=True)
            rows = []
            for n in FRAME_COUNTS[1:] if replicate else FRAME_COUNTS:
                path = report / f'frames_{n}.json'
                inputs = dict(weights=receipt['sha256'], windows=window_hash, seed=seed, frames=n)
                if path.exists():
                    record = json.loads(path.read_text(encoding='utf-8'))
                    if record['inputs'] != inputs:
                        raise ValueError(f'Changed evaluation inputs: {path}')
                    row = record['row']
                else:
                    print(f'Evaluating {n} frames, seed {seed}.', flush=True)
                    starts = windows[f'frames_{n}_seed_{seed}']
                    np.testing.assert_array_equal(starts, window_starts(len(test), n, seed))
                    dataset = TestEvidence(test, starts, n, mask_all_copies=True)
                    row = dict(frames=n, mask_seed=seed if n else '', **evaluate(
                        frozen, module, dataset, config, device, **({'prior': prior} if upgrade else {})))
                    row['old_vs_saved_pp'] = row['old_top1'] - float(reference[seed, n][MODELS[1]])
                    if abs(row['old_vs_saved_pp']) > 0.1:
                        raise ValueError(f'Old model replay differs by more than 0.1 pp: {row}')
                    json_write(path, dict(inputs=inputs, row=row))
                if v1_reference and abs(row['prior_top1'] - v1_reference[n]) > 0.1:
                    raise ValueError(f'Multiscale v1 replay differs by more than 0.1 pp at {n} frames')
                rows.append(row)
                print(f"{n} frames: old {row['old_top1']:.3f}, new {row['new_top1']:.3f}, "
                      f"delta {row['delta_pp']:+.3f} pp, fully hidden {row['fully_hidden']}.", flush=True)
            write_csv(report / 'comparison.csv', rows)
            summary = []
            variants = list(zip((*MODELS, NEW), ('repair_top1', 'old_top1', 'new_top1')))
            if upgrade:
                variants[-1:] = [(NEW, 'prior_top1'), (UPGRADE, 'new_top1')]
            for name, key in variants:
                scores = {f"frames_{r['frames']}": r[key] for r in rows}
                avg = mean(r[key] for r in rows if r['frames'])
                seed_used = continuation_seed if name == UPGRADE else base_seed
                summary.append(dict(model=name, train_seed=seed_used, **scores, occluded_mean=avg))
                print(f'{name}: occluded mean {avg:.3f}%', flush=True)
            write_csv(report / 'summary.csv', summary)
            json_write(report / 'metadata.json', dict(training=receipt, mask_seed=seed,
                       artifacts={n: digest(report / n) for n in ('summary.csv', 'comparison.csv')}))
            print(f'Saved {report}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ntu60', action='store_true', help='Use NTU60 X-Sub instead of NTU120 X-Set.')
    parser.add_argument('--replicate', action='store_true', help='Evaluate existing weights on masks 2027 and 2028.')
    parser.add_argument('--upgrade', action='store_true', help='Continue the saved multiscale branch for two epochs.')
    parser.add_argument('--continuation-seed', type=int, default=1,
                        help='Train-seed for the two-epoch continuation, with the same v1 initialization.')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or args.device < 0:
        parser.error('Use Linux CUDA with a nonnegative device index.')
    if args.continuation_seed <= 0 or (args.continuation_seed != 1 and not args.upgrade):
        parser.error('A positive continuation seed other than 1 requires --upgrade.')
    import fcntl
    job = next(j for j in experiments(args.device) if j.ntu120_xset != args.ntu60)
    with (job.out / 'multiscale_v1.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This experiment is already running.')
        run(job, args.replicate, upgrade=args.upgrade, continuation_seed=args.continuation_seed)


if __name__ == '__main__':
    main()
