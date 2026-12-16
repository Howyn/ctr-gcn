"""One 30-epoch student per split, with a cached clean teacher and fixed test windows."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, window_starts
from feeders.feeder_reliable_bimamba import Windows, training_probabilities
from model.ctrgcn_reliable_bimamba import Model
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, configured_feeder, json_write, load_evaluation_model
from tools.run_frame300_parallel15 import backbone_config
from tools.run_frame300_parallel30 import experiments
from tools.run_frame_occlusion import write_csv


EPOCHS = 30
BATCH = 32
MASK_SEED = MASK_SEEDS[0]


def atomic_save(path, obj):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        torch.save(obj, temporary)
        temporary.replace(path)


def schedule(epoch):
    # Keep the clean baseline's SGD recipe, with a slower decay for the new modules.
    backbone_lr = .025 * min(epoch / 2, 1.) * .1 ** ((epoch > 18) + (epoch > 26))
    branch_lr = min(epoch / 2, 1.) * (.00005 + .00045 * (1 + math.cos(math.pi * epoch / 30)) / 2)
    return backbone_lr, branch_lr


def student(config, variant, device):
    torch.manual_seed(config['seed'])
    model = Model(variant=variant, **config['model_args']).to(device)
    backbone, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not name.startswith(('repair.', 'visible.')):
            backbone.append(p)
        elif p.ndim < 2 or getattr(p, '_no_weight_decay', False):
            no_decay.append(p)
        else:
            decay.append(p)
    opts = [torch.optim.SGD(backbone, lr=.025, momentum=.9, nesterov=True, weight_decay=.0004)]
    if decay:
        opts.append(torch.optim.AdamW([dict(params=decay), dict(params=no_decay, weight_decay=0.)],
                                      lr=.0005, weight_decay=.01))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda', init_scale=1024.)
    return model, opts, scaler


def objective(logits, targets, teacher, observed):
    # No action evidence remains if every original frame was lost. Count these
    # samples at test time, but do not supervise arbitrary guesses on them.
    valid = observed.any(dim=(1, 2))
    ce = F.cross_entropy(logits.float(), targets, reduction='none')
    kd = F.kl_div(F.log_softmax(logits.float() / 2, dim=1), F.softmax(teacher.float() / 2, dim=1),
                  reduction='none').sum(1) * 4
    return ((.75 * ce + .25 * kd) * valid).sum() / valid.sum().clamp_min(1)


def update(state, batch, micro):
    model, opts, scaler = state
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    losses = []
    for rows in zip(*(x.split(micro) for x in batch)):
        data, observed, trust, labels, teacher = rows
        with torch.autocast('cuda', enabled=data.is_cuda):
            logits = model(data, observed, trust)
            loss = objective(logits, labels, teacher, observed) * len(data) / len(batch[0])
        scaler.scale(loss).backward()
        losses.append(loss.detach())
    for opt in opts:
        scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.)
    if torch.isfinite(norm):
        for opt in opts:
            scaler.step(opt)
    scaler.update()
    return sum(losses), norm


def probe(config, variant, device, micro):
    state = student(config, variant, device)
    model = state[0]
    xyz = torch.randn(BATCH, 9, 300, 25, 2, device=device)
    observed = torch.ones(BATCH, 2, 300, device=device, dtype=torch.bool)
    trust = torch.ones(BATCH, 2, 300, 3, device=device)
    observed[:, :, 20:60] = False
    xyz[:, :, 20:60] = 0
    trust[:, :, 20:60] = 0
    observed[0], xyz[0], trust[0] = False, 0., 0.
    batch = (xyz, observed, trust, torch.arange(BATCH, device=device) % model.num_class,
             torch.zeros(BATCH, model.num_class, device=device))
    ok = 0
    for _ in range(12):
        loss, norm = update(state, batch, micro)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite preflight loss.')
        if torch.isfinite(norm):
            ok += 1
        if ok == 2:
            for p in (model.fc.weight, model.repair.mamba.in_proj.weight if model.repair else None,
                      model.visible.filters[0].weight if model.visible else None):
                if p is not None and (p.grad is None or not p.grad.count_nonzero()):
                    raise RuntimeError('Preflight: no gradient through an active module.')
            print(f'Forward/backward passed, microbatch {micro}, loss {loss.item():.4f}.', flush=True)
            return
    raise RuntimeError('Gradient scaling did not stabilize.')


def select_micro(config, variant, device):
    for micro in (32, 16, 8):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            probe(config, variant, device, micro)
            return micro
        except torch.cuda.OutOfMemoryError:
            print(f'Microbatch {micro} exceeds GPU memory. Retrying with gradient accumulation.', flush=True)
    raise RuntimeError('Insufficient free GPU memory even at microbatch 8.')


def loader(dataset, seed, train=False, workers=1):
    return DataLoader(dataset, batch_size=BATCH, shuffle=train, drop_last=train, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed), pin_memory=torch.cuda.is_available(),
                      prefetch_factor=1 if workers else None)


def checked_windows(job, config, path):
    test = configured_feeder(config, 'test')
    if test.split != 'test' or len(test) != job.split_sizes['test']:
        raise ValueError('Unexpected test split.')
    windows = {}
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['samples'], test.sample_name)
        for n in FRAME_COUNTS:
            windows[n] = archive[f'frames_{n}_seed_{MASK_SEED}']
            np.testing.assert_array_equal(windows[n], window_starts(len(test), n, MASK_SEED))
    return test, windows


def prepare(job, variant, revision, device):
    import yaml

    print(f'Preparing {job.split_name} and checking source files.', flush=True)
    root = job.out
    suite = json.loads((root / 'suite.json').read_text(encoding='utf-8'))
    teacher = suite['backbones']['ctrgcn']
    folder = root / 'ctrgcn/train'
    weights = folder / Path(teacher['checkpoint']).name
    config = backbone_config(job, 'ctrgcn')
    original = yaml.safe_load((folder / 'launch.yaml').read_text(encoding='utf-8'))
    original['device'] = config['device']
    if (original != config or teacher['epoch'] != 30 or suite['split'] != job.split_name
            or suite['mask_policy'] != 'all_copies' or suite['mask_seed'] != MASK_SEED):
        raise ValueError('Expected the original 30-epoch CTR-GCN and all-copy windows.')
    for path, expected in ((job.data, teacher['data_sha256']), (weights, teacher['checkpoint_sha256']),
                           (folder / 'launch.yaml', teacher['launch_config_sha256']),
                           (root / 'windows.npz', suite['artifacts']['windows.npz'])):
        if digest(path, show_progress=path == job.data) != expected:
            raise ValueError(f'Changed source: {path}')
    checked_windows(job, config, root / 'windows.npz')
    train = configured_feeder(config, 'train')
    if train.split != 'train' or len(train) != job.split_sizes['train']:
        raise ValueError('Unexpected training split.')
    del train
    out = root.parent / f'reliable_bimamba30_{variant}'
    out.mkdir(exist_ok=True)
    settings = dict(split=job.split_name, variant=variant, git_commit=revision,
                    teacher_sha256=teacher['checkpoint_sha256'], data_sha256=teacher['data_sha256'],
                    windows_sha256=suite['artifacts']['windows.npz'], seed=config['seed'], batch=BATCH,
                    epochs=EPOCHS, mask_seed=MASK_SEED, frames=list(FRAME_COUNTS), mask_policy='all_copies',
                    temperature=2., kd_weight=.25, model_args=config['model_args'],
                    schedule=[dict(epoch=e, lr=list(schedule(e)), sampling=list(training_probabilities(e)))
                              for e in range(1, EPOCHS + 1)])
    path = out / 'settings.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if previous and previous != dict(settings, micro=previous['micro']):
        raise ValueError(f'Incompatible existing settings: {path}')
    if previous:
        settings = previous
    else:
        settings['micro'] = select_micro(config, variant, device)
        json_write(path, settings)
    print(f"{job.split_name} ready: batch {BATCH}, microbatch {settings['micro']}.", flush=True)
    return job, config, settings, weights, out


@torch.no_grad()
def teacher_predictions(train, config, weights, out, settings, device):
    if train.split != 'train':
        raise ValueError('Cannot distill from a test sample.')
    path = out / 'train_logits.pt'
    expected = (len(train), config['model_args']['num_class'])
    if path.exists():
        cached = torch.load(path, map_location='cpu', weights_only=True)
        if cached['settings'] != settings:
            raise ValueError('Teacher cache mismatch.')
        scores = cached['scores']
    else:
        teacher, _ = load_evaluation_model(config, weights)
        scores = torch.full(expected, torch.nan, device=device)
        batches = loader(train, settings['seed'], workers=config['num_worker'])
        for step, (data, _, index) in enumerate(batches, 1):
            with torch.autocast('cuda', enabled=device.type == 'cuda'):
                scores[index.to(device)] = teacher(data.to(device, non_blocking=True)).float()
            if step % 300 == 0 or step == len(batches):
                print(f'Caching clean train logits {step}/{len(batches)}.', flush=True)
        scores = scores.cpu()
    if scores.shape != expected or not torch.isfinite(scores).all():
        raise ValueError('Invalid teacher predictions.')
    if not path.exists():
        atomic_save(path, dict(scores=scores, settings=settings))
    return scores


def fit(job, config, settings, weights, out, device):
    final = out / 'epoch30.pt'
    latest = out / 'resume.pt'
    state = student(config, settings['variant'], device)
    model, opts, scaler = state
    completed = 0
    if final.exists() or latest.exists():
        saved = torch.load(final if final.exists() else latest, map_location='cpu', weights_only=True)
        if saved['settings'] != settings:
            raise ValueError('Checkpoint settings changed.')
        model.load_state_dict(saved['model'], strict=True)
        completed = saved['epoch']
        print(f'Loaded epoch {completed}.', flush=True)
        if final.exists():
            if completed != EPOCHS:
                raise ValueError('Wrong final epoch.')
            return model.eval()
        for opt, value in zip(opts, saved['optimizers']):
            opt.load_state_dict(value)
        scaler.load_state_dict(saved['scaler'])
        del saved
    train = configured_feeder(config, 'train')
    teacher = teacher_predictions(train, config, weights, out, settings, device)
    micro = settings['micro']
    for epoch in range(completed + 1, EPOCHS + 1):
        start = time.monotonic()
        model.train()
        for opt, lr in zip(opts, schedule(epoch)):
            for group in opt.param_groups:
                group['lr'] = lr
        data = Windows.training(train, settings['seed'], epoch)
        batches = loader(data, settings['seed'] + epoch, True, config['num_worker'])
        print(f'{job.split_name} epoch {epoch}/{EPOCHS} LR {schedule(epoch)}, '
              f'mask probabilities {training_probabilities(epoch)}', flush=True)
        skipped, total = 0, 0.
        for step, (x, observed, trust, labels, index) in enumerate(batches, 1):
            batch = [a.to(device, non_blocking=True) for a in (x, observed, trust, labels, teacher[index])]
            loss, norm = update(state, batch, micro)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at epoch {epoch}, batch {step}.')
            skipped += int(not torch.isfinite(norm))
            if skipped > max(15, step // 10):
                raise RuntimeError('Persistent nonfinite gradients.')
            total += loss.item()
            if step == 1 or step % 250 == 0 or step == len(batches):
                print(f'  {step}/{len(batches)} loss {total/step:.4f}, skipped {skipped}, '
                      f'elapsed {time.monotonic()-start:.1f}s', flush=True)
        if skipped == len(batches) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('Invalid backbone update.')
        atomic_save(latest, dict(model=model.state_dict(), epoch=epoch, settings=settings,
                                 optimizers=[o.state_dict() for o in opts], scaler=scaler.state_dict()))
        elapsed = time.monotonic() - start
        hours = elapsed * (EPOCHS - epoch) / 3600
        print(f'Epoch {epoch} saved in {elapsed:.1f}s. Estimated remaining training time '
              f'on this split: {hours:.2f}h (excluding evaluation).', flush=True)
    atomic_save(final, dict(model=model.state_dict(), epoch=EPOCHS, settings=settings))
    return model.eval()


@torch.inference_mode()
def evaluate(job, config, settings, out, device, model):
    test, windows = checked_windows(job, config, job.out / 'windows.npz')
    weight_hash = digest(out / 'epoch30.pt')
    rows = []
    for n in FRAME_COUNTS:
        path = out / f'frames_{n}.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['checkpoint'] != weight_hash or saved['settings'] != settings:
                raise ValueError(f'Stale evaluation at {path}')
            row = saved['row']
        else:
            data = Windows(test, n, windows[n])
            batches = loader(data, settings['seed'], workers=config['num_worker'])
            hits, hidden, total = 0, 0, 0
            for step, (x, visible, trust, labels, _) in enumerate(batches, 1):
                hidden += int((~visible.any(dim=(1, 2))).sum())
                with torch.autocast('cuda', enabled=device.type == 'cuda'):
                    scores = model(x.to(device), visible.to(device), trust.to(device))
                if not torch.isfinite(scores).all():
                    raise RuntimeError('Nonfinite evaluation scores.')
                hits += int((scores.argmax(1).cpu() == labels).sum())
                total += len(labels)
                if step % 400 == 0:
                    print(f'  {n} frames: {total}/{len(test)}', flush=True)
            row = dict(frames=n, mask_seed=MASK_SEED if n else '', samples=total, fully_hidden=hidden,
                       correct=hits, top1=100 * hits / total)
            json_write(path, dict(checkpoint=weight_hash, settings=settings, row=row))
        if (row['frames'] != n or row['samples'] != len(test) or not 0 <= row['correct'] <= len(test)
                or row['top1'] != 100 * row['correct'] / len(test)):
            raise ValueError(f'Invalid evaluation at {path}')
        rows.append(row)
        print(f"{job.split_name} {n} frames: {row['top1']:.3f}%, fully hidden {row['fully_hidden']}.", flush=True)
    result = dict(model=out.name, train_seed=settings['seed'],
                  **{f"frames_{r['frames']}": r['top1'] for r in rows},
                  occluded_mean=mean(r['top1'] for r in rows[1:]))
    write_csv(out / 'summary.csv', [result])
    write_csv(out / 'per_mask.csv', rows)
    names = ['settings.json', 'epoch30.pt', 'summary.csv', 'per_mask.csv'] + [f'frames_{n}.json' for n in FRAME_COUNTS]
    artifacts = {name: digest(out / name) for name in names}
    if artifacts['epoch30.pt'] != weight_hash:
        raise ValueError('Final weights changed during evaluation.')
    json_write(out / 'completed.json', dict(settings=settings, artifacts=artifacts, scores=result,
                                            parameters=sum(p.numel() for p in model.parameters())))
    print(f"Saved {out / 'summary.csv'}, occluded mean {result['occluded_mean']:.3f}%.", flush=True)


def verify(out, settings):
    record = json.loads((out / 'completed.json').read_text(encoding='utf-8'))
    expected = ['settings.json', 'epoch30.pt', 'summary.csv', 'per_mask.csv'] + [f'frames_{n}.json' for n in FRAME_COUNTS]
    if record['settings'] != settings or any(digest(out / n) != record['artifacts'][n] for n in expected):
        raise ValueError(f'Incomplete or changed results: {out}')
    return record['scores']


def run(args, work):
    if args.shutdown:
        check_shutdown_command(SHUTDOWN)
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda', args.device)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    jobs = [job for job in reversed(list(experiments(args.device)))
            if args.dataset == 'both' or job.ntu120_xset == (args.dataset == 'ntu120')]
    pending = [prepare(job, args.variant, revision, device) for job in jobs]
    for job, config, settings, weights, out in pending:
        if not (out / 'completed.json').exists():
            gc.collect()
            torch.cuda.empty_cache()
            print(f'Starting {job.split_name} in {out}', flush=True)
            model = fit(job, config, settings, weights, out, device)
            evaluate(job, config, settings, out, device, model)
            del model
        verify(out, settings)
    results = {job.split_name: verify(out, settings) for job, _, settings, _, out in pending}
    json_write(work / f'reliable_bimamba30_{args.variant}_{args.dataset}.json', results)
    print(f'All requested results verified: {results}', flush=True)
    if args.shutdown:
        os.sync()
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--dataset', choices=('both', 'ntu120', 'ntu60'), default='both')
    parser.add_argument('--variant', choices=('full', 'backbone', 'main', 'aux'), default='full')
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or args.device < 0:
        parser.error('Use Linux CUDA with a nonnegative device index.')
    import fcntl

    work = ROOT / 'work_dir'
    work.mkdir(exist_ok=True)
    with (work / 'reliable_bimamba30.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another reliable BiMamba experiment is running.')
        run(args, work)


if __name__ == '__main__':
    main()
