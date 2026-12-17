"""Clean-only 30-epoch part BiMamba, with paired inference ablations on saved windows."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import torch
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS
from feeders.feeder_reliable_bimamba import inputs
from model.ctrgcn_clean_bimamba import Model, ablations, baseline_with_aux, temporal_weights
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, configured_feeder, json_write, load_evaluation_model
from tools.run_frame300_parallel15 import BACKBONES, backbone_config
from tools.run_frame300_parallel30 import experiments, read_csv
from tools.run_frame_occlusion import write_csv
from tools.run_reliable_bimamba30 import BATCH, MASK_SEED, atomic_save, checked_windows, loader


MODES = ('zero', 'interp')
VARIANTS = ('ctrgcn_aux', 'parallel_mamba_aux', 'ungated', 'main', 'main_pool', 'main_graph', 'full')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class TestWindows(torch.utils.data.Dataset):
    """Only used after fitting. Both modes start from the same masked XYZ."""
    def __init__(self, feeder, starts, n, mode):
        if feeder.split != 'test' or mode not in MODES or len(starts) != len(feeder):
            raise ValueError('Expected the complete test split and one start per sample.')
        self.feeder, self.starts, self.n, self.mode = feeder, starts, n, mode

    def __len__(self):
        return len(self.feeder)

    def __getitem__(self, index):
        x, visible, confidence = inputs(self.feeder.raw_sample(index), int(self.starts[index]),
                                        self.n, interpolate=self.mode == 'interp')
        return x, confidence, int(self.feeder.label[index]), not visible.any()


def prepare(job, revision):
    print(f'Checking {job.split_name} data, both original models and test windows.', flush=True)
    root = job.out
    suite = read_json(root / 'suite.json')
    if (suite['split'] != job.split_name or suite['backbone_epochs'] != 30
            or suite['mask_seed'] != MASK_SEED or tuple(suite['frame_counts']) != FRAME_COUNTS
            or suite['mask_policy'] != 'all_copies' or suite['batch_size'] != BATCH
            or suite['source_windows_sha256'] != suite['artifacts']['windows.npz']):
        raise ValueError(f'Unexpected source experiment: {root}')
    for name in ('windows.npz', 'summary.csv'):
        if digest(root / name) != suite['artifacts'][name]:
            raise ValueError(f'Changed input: {root / name}')
    data_hash = digest(job.data, show_progress=True)
    paths = {}
    for variant in BACKBONES:
        base = suite['backbones'][variant]
        folder = root / variant / 'train'
        paths[variant] = folder / Path(base['checkpoint']).name
        original = yaml.safe_load((folder / 'launch.yaml').read_text(encoding='utf-8'))
        original['device'] = [job.device]
        if (original != backbone_config(job, variant) or base['epoch'] != 30
                or base['data_sha256'] != data_hash or digest(paths[variant]) != base['checkpoint_sha256']
                or digest(folder / 'launch.yaml') != base['launch_config_sha256']
                or base['source_windows_sha256'] != suite['source_windows_sha256']):
            raise ValueError(f'Incompatible baseline: {folder}')
    out = root.parent / 'clean_bimamba30'
    config = backbone_config(job, 'ctrgcn')
    config.update(model='model.ctrgcn_clean_bimamba.Model', work_dir=str(out))
    checked_windows(job, config, root / 'windows.npz')
    train = configured_feeder(config, 'train')
    if train.split != 'train' or len(train) != job.split_sizes['train'] or train.rotation_radians:
        raise ValueError('Expected the complete clean training split without augmentation.')
    settings = dict(split=job.split_name, git_commit=revision, config=config, data_sha256=data_hash,
                    source_sha256=digest(root / 'suite.json'), windows_sha256=suite['source_windows_sha256'],
                    train_mask=False, loss='cross_entropy', teacher=False, mask_seed=MASK_SEED,
                    mask_policy='all_copies', frame_counts=list(FRAME_COUNTS), modes=list(MODES),
                    support_windows=[3, 5, 9], distance_scale=6)
    out.mkdir(exist_ok=True)
    path = out / 'settings.json'
    if path.exists():
        if read_json(path) != settings:
            raise ValueError(f'Incompatible previous run: {path}')
    elif any(out.iterdir()):
        raise ValueError(f'Cannot verify existing output: {out}')
    else:
        json_write(path, settings)
    return job, settings, paths, out


def lr_at(config, epoch):
    """One-based epoch. Same warm-up and decay boundaries as main.py."""
    return (config['base_lr'] * min(1., epoch / config['warm_up_epoch'])
            * config['lr_decay_rate'] ** sum(epoch > step for step in config['step']))


def new_state(config, device):
    torch.manual_seed(config['seed'])
    model = Model(**config['model_args']).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=config['base_lr'], momentum=.9,
                          nesterov=config['nesterov'], weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and config['amp'])
    return model, opt, scaler


def update(state, x, labels):
    model, opt, scaler = state
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', enabled=scaler.is_enabled()):
        logits = model(x)
        loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite clean loss.')
    scale = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.item(), (logits.detach().argmax(1) == labels).sum().item(), scaler.get_scale() < scale


def preflight(job, settings, paths, device):
    """Throw away all probe parameters. No masked inputs enter an optimizer."""
    config = settings['config']
    state = new_state(config, device)
    x = torch.randn(BATCH, 9, 300, 25, 2, device=device)
    labels = torch.arange(BATCH, device=device) % config['model_args']['num_class']
    successes = 0
    for _ in range(16):
        _, _, skipped = update(state, x, labels)
        successes += int(not skipped)
        if successes == 2:
            break
    grad = state[0].repair.mamba.in_proj.weight.grad
    if successes < 2 or grad is None or not grad.count_nonzero() or not torch.isfinite(grad).all():
        raise RuntimeError('AMP preflight failed to update the Mamba path.')
    with torch.inference_mode(), torch.autocast('cuda', enabled=device.type == 'cuda'):
        x[0] = 0
        x[1:, :, :50] = 0
        confidence = torch.ones(BATCH, 2, 300, 3, device=device)
        confidence[0] = 0
        confidence[1:, :, :50] = 0
        scores = ablations(state[0].eval(), x, confidence)
        for name, model in load_baselines(job, paths).items():
            scores[name] = baseline_with_aux(model, x, temporal_weights(confidence))
        if not all(torch.isfinite(v).all() for v in scores.values()):
            raise RuntimeError('Invalid predictions on missing data.')
    print(f'{job.split_name} batch {BATCH} AMP and all evaluation paths passed.', flush=True)


def fit(settings, out, device):
    config = settings['config']
    epochs = config['num_epoch']
    state = new_state(config, device)
    model, opt, scaler = state
    final, latest = out / 'epoch30.pt', out / 'resume.pt'
    if final.exists():
        model.load_state_dict(torch.load(final, map_location='cpu', weights_only=True))
        return model.eval()
    train = configured_feeder(config, 'train')
    if train.split != 'train':
        raise ValueError('Only clean training samples are allowed.')
    completed = 0
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved['settings'] != settings or not 1 <= saved['epoch'] <= epochs:
            raise ValueError('Invalid training checkpoint.')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        completed = saved['epoch']
        print(f'Resuming after epoch {completed}.', flush=True)
        del saved
    # Match main.py's sampler. When restoring persistent workers, draw their
    # new base seed separately so it cannot shift the next epoch's shuffle.
    workers = config['num_worker']
    worker_rng = torch.Generator().manual_seed(config['seed']) if completed and workers else None
    batches = torch.utils.data.DataLoader(
        train, sampler=torch.utils.data.RandomSampler(train), batch_size=config['batch_size'],
        drop_last=True, num_workers=workers, persistent_workers=bool(workers),
        pin_memory=device.type == 'cuda', generator=worker_rng)
    for epoch in range(completed + 1, epochs + 1):
        started = time.monotonic()
        lr = lr_at(config, epoch)
        opt.param_groups[0]['lr'] = lr
        model.train()
        print(f"{settings['split']} clean epoch {epoch}/{epochs}, LR {lr:g}", flush=True)
        total_loss, correct, skipped = 0., 0, 0
        for step, (x, labels, _) in enumerate(batches, 1):
            loss, hits, overflow = update(state, x.to(device, non_blocking=True),
                                          labels.to(device, dtype=torch.long, non_blocking=True))
            total_loss += loss
            correct += hits
            skipped += int(overflow)
            if skipped > max(15, step // 10):
                raise RuntimeError('Persistent AMP overflow.')
            if step == 1 or step % 250 == 0 or step == len(batches):
                print(f'  {step}/{len(batches)} loss {total_loss/step:.4f}, '
                      f'train acc {100*correct/(step*config["batch_size"]):.2f}%, skipped {skipped}, '
                      f'elapsed {time.monotonic()-started:.1f}s', flush=True)
        if skipped == len(batches) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('Invalid training update.')
        atomic_save(latest, dict(epoch=epoch, settings=settings, model=model.state_dict(),
                                 optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                 cpu_rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
        if epoch in config['checkpoint_epochs']:
            atomic_save(out / f'epoch{epoch}.pt', model.state_dict())
        seconds = time.monotonic() - started
        print(f'Epoch {epoch} saved in {seconds:.1f}s. Estimated remaining training on this split '
              f'{seconds*(epochs-epoch)/3600:.2f}h excluding evaluation.', flush=True)
    atomic_save(final, model.state_dict())
    return model.eval()


def load_baselines(job, paths):
    return {name: load_evaluation_model(backbone_config(job, name), path)[0] for name, path in paths.items()}

@torch.inference_mode()
def score(model, originals, dataset, config, device):
    batches = loader(dataset, config['seed'], workers=config['num_worker'])
    total = hidden = fixed = broken = 0
    hits = {name: 0 for name in VARIANTS}
    for step, (x, confidence, labels, empty) in enumerate(batches, 1):
        x = x.to(device, non_blocking=True)
        confidence = confidence.to(device, non_blocking=True) if dataset.n else None
        with torch.autocast('cuda', enabled=device.type == 'cuda' and config['amp']):
            scores = ablations(model, x, confidence)
            weights = temporal_weights(confidence) if dataset.n else None
            for name, baseline in originals.items():
                scores[name + '_aux'] = (baseline_with_aux(baseline, x, weights)
                                          if dataset.n else baseline(x))
        stacked = torch.stack([scores[key].float() for key in hits])
        if not torch.isfinite(stacked).all():
            raise RuntimeError('Nonfinite evaluation logits.')
        correct = dict(zip(hits, stacked.argmax(-1).cpu() == labels))
        for name in hits:
            hits[name] += int(correct[name].sum())
        fixed += int((correct['full'] & ~correct['main']).sum())
        broken += int((~correct['full'] & correct['main']).sum())
        hidden += int(empty.sum())
        total += len(labels)
        if step % 200 == 0:
            print(f'  {dataset.mode} {dataset.n} frames: {total}/{len(dataset)}', flush=True)
    return dict(samples=total, fully_hidden=hidden, hits=hits, fixed=fixed, broken=broken)


def validate_counts(row, size, n):
    hits = row['hits']
    if (row['samples'] != size or set(hits) != set(VARIANTS)
            or any(not isinstance(v, int) or not 0 <= v <= size
                   for v in (*hits.values(), row['fixed'], row['broken'], row['fully_hidden']))
            or hits['full'] - hits['main'] != row['fixed'] - row['broken']
            or row['fixed'] > size - hits['main'] or row['broken'] > hits['main']
            or (not n and (row['fully_hidden'] or row['fixed'] or row['broken']
                          or len({hits[k] for k in VARIANTS[2:]}) != 1))):
        raise ValueError(f'Invalid paired counts at {n} frames.')


def tables(job, rows, seed):
    size = job.split_sizes['test']
    source = {r['model']: r for r in read_csv(job.out / 'summary.csv')}
    summary, pairs = [], []
    for mode in MODES:
        by_model = {name: [] for name in (*BACKBONES, *VARIANTS)}
        for n in FRAME_COUNTS:
            row = rows[mode, n]
            validate_counts(row, size, n)
            values = {k: 100 * v / size for k, v in row['hits'].items()}
            for name in BACKBONES:
                saved = source[name + '_' + mode]
                value = float(saved[f'frames_{n}'])
                if int(saved['train_seed']) != seed or not 0 <= value <= 100:
                    raise ValueError(f'Unexpected saved scores for {name}.')
                values[name] = value
            for name in by_model:
                by_model[name].append(values[name])
            pairs.append(dict(mode=mode, frames=n, mask_seed=MASK_SEED if n else '', samples=size,
                              fully_hidden=row['fully_hidden'], **values,
                              full_vs_main_pp=values['full']-values['main'],
                              full_vs_parallel_pp=values['full']-values['parallel_mamba'],
                              full_vs_ctrgcn_pp=values['full']-values['ctrgcn'],
                              fixed_vs_main=row['fixed'], broken_vs_main=row['broken']))
        for name, scores in by_model.items():
            summary.append(dict(model=name+'_'+mode, train_seed=seed,
                                **{f'frames_{n}': v for n, v in zip(FRAME_COUNTS, scores)},
                                occluded_mean=mean(scores[1:])))
    return summary, pairs


def evaluate(job, settings, paths, out, device, model):
    config = settings['config']
    test, windows = checked_windows(job, config, job.out / 'windows.npz')
    originals = load_baselines(job, paths)
    weights = digest(out / 'epoch30.pt')
    files = ['settings.json', 'summary.csv', 'comparison.csv', 'epoch30.pt']
    rows = {}
    for n in FRAME_COUNTS:
        for mode in MODES:
            if not n and mode == 'interp':
                rows[mode, n] = rows['zero', 0]
                continue
            path = out / f'{mode}_{n}.json'
            files.append(path.name)
            key = dict(mode=mode, frames=n, checkpoint=weights, settings=digest(out / 'settings.json'))
            if path.exists():
                saved = read_json(path)
                if saved['key'] != key:
                    raise ValueError(f'Stale results: {path}')
                row = saved['counts']
            else:
                print(f'Evaluating {job.split_name} {mode}, {n} frames.', flush=True)
                row = score(model, originals, TestWindows(test, windows[n], n, mode), config, device)
                validate_counts(row, len(test), n)
                json_write(path, dict(key=key, counts=row))
            validate_counts(row, len(test), n)
            rows[mode, n] = row
            print(f"{job.split_name} {mode} {n} frames: full {100*row['hits']['full']/len(test):.3f}%, "
                  f"fully hidden {row['fully_hidden']}.", flush=True)
        if rows['zero', n]['fully_hidden'] != rows['interp', n]['fully_hidden']:
            raise ValueError('Input modes disagree on fully hidden samples.')
    summary, pairs = tables(job, rows, config['seed'])
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'comparison.csv', pairs)
    artifacts = {name: digest(out / name) for name in files}
    if artifacts['epoch30.pt'] != weights:
        raise ValueError('Model changed during evaluation.')
    parameters = {k: sum(p.numel() for p in v.parameters()) for k, v in dict(originals, full=model).items()}
    json_write(out / 'completed.json', dict(settings=settings, parameters=parameters, artifacts=artifacts,
                                            saved_baselines=list(BACKBONES), summary=summary))


def verify(out, settings):
    record = read_json(out / 'completed.json')
    files = {'settings.json', 'epoch30.pt', 'summary.csv', 'comparison.csv'}
    files.update(f'{mode}_{n}.json' for n in FRAME_COUNTS for mode in MODES if n or mode == 'zero')
    if (record['settings'] != settings or set(record['artifacts']) != files
            or any(digest(out / f) != record['artifacts'][f] for f in files)):
        raise ValueError(f'Incomplete or changed results: {out}')
    expected = [name + '_' + mode for mode in MODES for name in (*BACKBONES, *VARIANTS)]
    rows = read_csv(out / 'summary.csv')
    if ([r['model'] for r in rows] != expected or len(record['summary']) != len(expected)
            or len(read_csv(out / 'comparison.csv')) != 2 * len(FRAME_COUNTS)):
        raise ValueError(f'Missing evaluation conditions: {out}')
    for row, saved in zip(rows, record['summary']):
        values = [float(row[f'frames_{n}']) for n in FRAME_COUNTS]
        if (row != {k: str(v) for k, v in saved.items()} or not all(0 <= v <= 100 for v in values)
                or not math.isclose(mean(values[1:]), float(row['occluded_mean']), abs_tol=1e-10)):
            raise ValueError(f'Invalid accuracy: {row}')
    return [r for r in record['summary'] if r['model'] in ('full_zero', 'full_interp')]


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
    pending = [prepare(job, revision) for job in reversed(list(experiments(args.device)))
               if args.dataset == 'both' or job.ntu120_xset == (args.dataset == 'ntu120')]
    for job, settings, paths, out in pending:
        if (out / 'completed.json').exists():
            verify(out, settings)
        else:
            preflight(job, settings, paths, device)
    for job, settings, paths, out in pending:
        if not (out / 'completed.json').exists():
            gc.collect()
            torch.cuda.empty_cache()
            print(f'Starting {job.split_name}: {out}', flush=True)
            model = fit(settings, out, device)
            evaluate(job, settings, paths, out, device, model)
            del model
        print(f'{job.split_name} verified: {verify(out, settings)}', flush=True)
    results = {job.split_name: verify(out, settings) for job, settings, _, out in pending}
    target = work / f'clean_bimamba30_{args.dataset}.json'
    json_write(target, results)
    if not results or read_json(target) != results:
        raise ValueError('Final results failed verification.')
    print(f'All requested results saved and verified: {target}', flush=True)
    if args.shutdown:
        os.sync()
        print('Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--dataset', choices=('both', 'ntu120', 'ntu60'), default='both')
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or args.device < 0:
        parser.error('Use Linux CUDA with a nonnegative device index.')
    import fcntl

    work = ROOT / 'work_dir'
    work.mkdir(exist_ok=True)
    with (work / 'clean_bimamba30.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another clean BiMamba experiment is already running.')
        run(args, work)


if __name__ == '__main__':
    main()
