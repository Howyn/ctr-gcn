"""Compare a single-scale residual with the archived forward MRC + MVSA."""

import argparse
from copy import deepcopy
import math
import os
from pathlib import Path
from statistics import mean
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.ctrgcn_multiscale_evidence import SingleScaleEvidence
from tools import run_frame300_forward_vsm as fw
from tools.run_frame300_parallel30 import experiments, read_csv

NAME = 'frame300_mvsa_budget'
ms, pc = fw.ms, fw.pc


def size(module):
    return sum(p.numel() for p in module.parameters())


def archived(job):
    folder = job.out / fw.NAME
    hashes = pc.read(ROOT / 'work_dir' / f'{fw.NAME}_verified.json')['sha256']
    files = [folder / 'summary.csv']
    for stage in ('base_vsm', 'multiscale_vsm', 'final_vsm'):
        files.extend(folder / stage / f for f in ('weights.pt', 'completed.json'))
    for path in files:
        pc.check_hash(path, hashes[path.relative_to(ROOT).as_posix()])
    config, device, model, gfc, source = fw.load_backbone(job)
    # All three receipts are mandatory above. fitted_branch validates and reloads them.
    frozen, multi, receipt = fw.train_branches(job, folder, config, device, model, gfc, source)
    references = {r['model']: r for r in read_csv(folder / 'summary.csv')}
    return config, device, frozen, multi, receipt, references


def control(job, out, config, device, frozen, receipt):
    torch.manual_seed(config['seed'])
    single = SingleScaleEvidence(frozen[0].num_class).to(device)
    n = job.split_sizes['train']
    common = dict(reference=receipt['sha256'], base=receipt['settings']['base_vsm_sha256'],
                  source=receipt['settings']['source'], seed=config['seed'], kernels=[5], width=214,
                  mix=192, optimizer='AdamW', weight_decay=0.01, batch=config['batch_size'],
                  temperature=ms.TEMPERATURE, kd_weight=ms.KD_WEIGHT)
    initial, first = fw.fitted_branch(
        out / 'single_initial', single, dict(common, epochs=ms.EPOCHS, lr=ms.LR),
        lambda: ms.fit(frozen, single, config, device, n))
    refined = deepcopy(initial).requires_grad_(True)
    return fw.fitted_branch(
        out / 'single_final', refined, dict(common, prior=first['sha256'], epochs=ms.UPGRADE_EPOCHS,
                                           lr=ms.UPGRADE_LR, extra_kd_weight=0.25,
                                           probabilities=[.12, .12, .20, .28, .28]),
        lambda: ms.fit(frozen, refined, config, device, n, prior=initial))


def compare(job):
    print(f'Checking forward archive: {job.split_name}', flush=True)
    config, device, frozen, multi, receipt, refs = archived(job)
    out = job.out / NAME
    out.mkdir(exist_ok=True)
    single, record = control(job, out, config, device, frozen, receipt)
    if size(single) - size(multi) != 174:
        raise ValueError('Unexpected residual parameter count')
    test, windows = fw.checked_test(config, job.out / 'windows.npz', test_samples=job.split_sizes['test'])
    rows = []
    for count in ms.FRAME_COUNTS:
        print(f'{job.split_name}: {count} frames', flush=True)
        path = out / f'frames_{count}.json'
        if not path.exists():
            ds = fw.visible.TestEvidence(test, windows[count], count, mask_all_copies=True)
            scores = ms.evaluate(frozen, multi, ds, config, device, prior=single)
            fw.json_write(path, dict(training=record, scores=scores))
        saved = pc.read(path)
        s = saved['scores']
        if saved['training'] != record or s['samples'] != len(test):
            raise ValueError(f'Inconsistent evaluation: {path}')
        for key, name in [('repair_top1', 'forward_gfc'), ('old_top1', 'forward_gfc_base_vsm'),
                          ('new_top1', 'forward_gfc_final_vsm')]:
            expected = float(refs[name][f'frames_{count}'])
            if not math.isclose(s[key], expected, abs_tol=pc.REPLAY_PP):
                raise ValueError(f'Failed archive replay for {name} at {count} frames')
        rows.append(dict(frames=count, mask_seed=ms.SEED if count else '', samples=s['samples'],
                         active=s['active'], mrc=s['repair_top1'], single=s['prior_top1'],
                         mvsa=s['new_top1'], mvsa_minus_single_pp=s['vs_v1_pp'],
                         fixed=s['vs_v1_fixed'], broken=s['vs_v1_broken']))
        print(f"Single {s['prior_top1']:.3f}, MVSA {s['new_top1']:.3f}, "
              f"delta {s['vs_v1_pp']:+.3f} pp", flush=True)
    summary = []
    for key, branch in [('mrc', None), ('single', single), ('mvsa', multi)]:
        extra = size(branch) if branch is not None else 0
        summary.append(dict(model=key, train_seed=config['seed'], residual_params=extra,
                            visible_params=extra + (size(frozen[2]) if branch is not None else 0),
                            **{f"frames_{r['frames']}": r[key] for r in rows},
                            occluded_mean=mean(r[key] for r in rows if r['frames'])))
    fw.write_csv(out / 'comparison.csv', rows)
    fw.write_csv(out / 'summary.csv', summary)
    delta = mean(r['mvsa_minus_single_pp'] for r in rows if r['frames'])
    fw.json_write(out / 'verified.json', dict(split=job.split_name, training=record, delta_pp=delta,
                  sha256={f: fw.digest(out / f) for f in ('comparison.csv', 'summary.csv')}))
    print(f'{job.split_name}: MVSA minus single {delta:+.3f} pp. Saved {out}', flush=True)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--dataset', choices=('ntu60', 'ntu120', 'both'), default='both')
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    with (ROOT / 'work_dir' / f'{NAME}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.device)
        if args.shutdown:
            fw.check_shutdown_command(fw.SHUTDOWN)
        for job in experiments(args.device):
            if args.dataset in ('both', 'ntu120' if job.ntu120_xset else 'ntu60'):
                compare(job)
                torch.cuda.empty_cache()
        if args.shutdown:
            os.sync()
            fw.request_shutdown(fw.SHUTDOWN)


if __name__ == '__main__':
    main()
