"""Train visible-evidence branches with a frozen single-direction GFC."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair
from model.ctrgcn_visible_evidence import VisibleEvidence
from model.ctrgcn_multiscale_evidence import MultiscaleEvidence
from tools import run_frame300_multiscale as ms
from tools import run_frame300_paper_controls as pc
from tools import run_frame300_stream_probe as probe
from tools import run_frame300_visible_evidence as visible
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, configured_feeder, json_write, load_evaluation_model
from tools.run_frame300_parallel15 import backbone_config, checked_test, fitted_branch
from tools.run_frame300_parallel30 import experiments
from tools.run_frame_occlusion import write_csv

NAME = 'frame300_forward_vsm'
MODES = ('li', 'forward', 'forward_vsm')


class CombinedVSM(nn.Module):
    """Expose the two frozen readouts as one classifier to the stream probe."""

    def __init__(self, base, extra):
        super().__init__()
        self.base = base
        self.extra = extra

    def forward(self, data, observed):
        return self.base(data, observed).float() + self.extra(data, observed).float()


def load_backbone(job):
    paths, source = pc.inspect(job)
    control = pc.destination(job)
    receipt = pc.read(control / 'verified.json')['sha256']
    for name in ('settings.json', 'forward.pt'):
        pc.check_hash(control / name, receipt[name])
    if pc.read(control / 'settings.json')['source'] != source:
        raise ValueError('Single-direction GFC uses different inputs')
    config = backbone_config(job, 'parallel_mamba')
    model, device = load_evaluation_model(config, paths['parallel_mamba'])
    model.requires_grad_(False)
    gfc = pc.load_weights(BidirectionalGapRepair(model.temporal_branch, use_reverse=False), control / 'forward.pt')
    return config, device, model, gfc, dict(**source, forward_sha256=receipt['forward.pt'])


def train_branches(job, out, config, device, model, gfc, source):
    model.eval().requires_grad_(False)
    gfc.eval().requires_grad_(False)
    settings = dict(source=source, split=job.split_name, seed=config['seed'], scan='forward')
    torch.manual_seed(config['seed'])
    base = VisibleEvidence(model.num_point, model.num_class).to(device)

    def fit_base():
        train = configured_feeder(config, 'train')
        if train.split != 'train' or len(train) != job.split_sizes['train']:
            raise ValueError('Unexpected training split')
        visible.train(model, gfc, base, visible.TrainingEvidence(train), config, device)

    base, receipt = fitted_branch(out / 'base_vsm', base, dict(
        settings, epochs=visible.EPOCHS, lr=visible.LR, weight_decay=visible.WEIGHT_DECAY), fit_base)
    frozen = (model, gfc, base)
    torch.manual_seed(config['seed'])
    extra = MultiscaleEvidence(model.num_class).to(device)
    extra, initial = fitted_branch(out / 'multiscale_vsm', extra, dict(
        settings, base_vsm_sha256=receipt['sha256'], epochs=ms.EPOCHS, lr=ms.LR,
        weight_decay=0.01, kd_weight=ms.KD_WEIGHT, temperature=ms.TEMPERATURE),
        lambda: ms.fit(frozen, extra, config, device, job.split_sizes['train']))
    refined = deepcopy(extra).requires_grad_(True)
    refined, final = fitted_branch(out / 'final_vsm', refined, dict(
        settings, base_vsm_sha256=receipt['sha256'], prior_sha256=initial['sha256'],
        epochs=ms.UPGRADE_EPOCHS, lr=ms.UPGRADE_LR, weight_decay=0.01,
        kd_weight=ms.KD_WEIGHT, temperature=ms.TEMPERATURE, extra_kd_weight=0.25,
        mask_probabilities=[.12, .12, .20, .28, .28]),
        lambda: ms.fit(frozen, refined, config, device, job.split_sizes['train'], prior=extra))
    return frozen, refined, final


def offline(job, out, config, device, test, windows, frozen, extra, receipt):
    rows = []
    for count in ms.FRAME_COUNTS:
        path = out / f'frames_{count}.json'
        if path.exists():
            record = pc.read(path)
            if record['training'] != receipt:
                raise ValueError(f'Evaluation has different weights: {path}')
            row = record['row']
        else:
            print(f'{job.split_name}: evaluating {count} frames.', flush=True)
            ds = visible.TestEvidence(test, windows[count], count, mask_all_copies=True)
            row = dict(frames=count, **ms.evaluate(frozen, extra, ds, config, device))
            json_write(path, dict(training=receipt, row=row))
        if row['frames'] != count or row['samples'] != job.split_sizes['test']:
            raise ValueError(f'Incomplete evaluation: {path}')
        rows.append(row)
    write_csv(out / 'comparison.csv', rows)
    summary = [dict(model=name, train_seed=config['seed'],
                    **{f"frames_{row['frames']}": row[key] for row in rows},
                    occluded_mean=mean(row[key] for row in rows[1:]))
               for name, key in [('forward_gfc', 'repair_top1'), ('forward_gfc_base_vsm', 'old_top1'),
                                 ('forward_gfc_final_vsm', 'new_top1')]]
    write_csv(out / 'summary.csv', summary)
    print(f'{job.split_name}: final VSM occluded mean {summary[-1]["occluded_mean"]:.3f}%', flush=True)


def streaming(out, config, device, test, frozen, extra, receipt):
    folder = out / 'stream'
    folder.mkdir(exist_ok=True)
    if (folder / 'verified.json').is_file():
        saved = pc.read(folder / 'verified.json')
        if saved['weights'] != receipt['sha256']:
            raise ValueError('Stream predictions use different weights')
        for name, checksum in saved['sha256'].items():
            pc.check_hash(folder / name, checksum)
        return
    model, gfc, base = frozen
    modules = (gfc, None, CombinedVSM(base, extra).eval())
    eligible = np.flatnonzero(pc.lengths(test) >= probe.TIMES[-1])
    if not len(eligible):
        raise ValueError('No clip covers all streaming decision times')
    ids = np.sort(np.random.default_rng(2026).choice(eligible, min(1024, len(eligible)), replace=False))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        rows, predictions = probe.evaluate(model, modules, test, ids, config, device, modes=MODES)
        timing = probe.latency(model, modules, test, ids, device, modes=MODES)
    if len(rows) != 30 or len(timing) != 6 or not all(np.isfinite(r['p95_ms']) for r in timing):
        raise ValueError('Incomplete stream metrics')
    write_csv(folder / 'accuracy.csv', rows)
    write_csv(folder / 'latency.csv', timing)
    np.savez_compressed(folder / 'predictions.npz', indices=ids, labels=np.asarray(test.label)[ids],
                        times=probe.TIMES, modes=MODES, predictions=predictions)
    json_write(folder / 'settings.json', dict(
        frames=list(probe.TIMES), history=probe.HISTORY, fps=probe.FPS, gap=list(probe.GAP),
        samples=len(ids), eligible=len(eligible), sample_seed=2026, device=torch.cuda.get_device_name(device),
        timing_scope='arrived XYZ to class prediction; excludes capture and skeleton tracking'))
    files = ('accuracy.csv', 'latency.csv', 'predictions.npz', 'settings.json')
    json_write(folder / 'verified.json', dict(weights=receipt['sha256'], sha256={f: digest(folder / f) for f in files}))


def run(device, shutdown):
    jobs = list(experiments(device))
    record = ROOT / 'work_dir' / f'{NAME}_verified.json'
    if record.exists():
        for path, checksum in pc.read(record)['sha256'].items():
            pc.check_hash(ROOT / path, checksum)
        print(f'Already verified: {record}', flush=True)
        return
    if shutdown:
        check_shutdown_command(SHUTDOWN)
    torch.cuda.set_device(device)
    files = []
    for job in reversed(jobs):
        out = job.out / NAME
        out.mkdir(exist_ok=True)
        config, cuda, model, gfc, source = load_backbone(job)
        frozen, extra, receipt = train_branches(job, out, config, cuda, model, gfc, source)
        test, windows = checked_test(config, job.out / 'windows.npz', test_samples=job.split_sizes['test'])
        offline(job, out, config, cuda, test, windows, frozen, extra, receipt)
        files.extend(out / name for name in ('summary.csv', 'comparison.csv'))
        for stage in ('base_vsm', 'multiscale_vsm', 'final_vsm'):
            files.extend(out / stage / name for name in ('weights.pt', 'completed.json'))
        if not job.ntu120_xset:
            streaming(out, config, cuda, test, frozen, extra, receipt)
            files.extend(out / 'stream' / name for name in
                         ('accuracy.csv', 'latency.csv', 'predictions.npz', 'settings.json', 'verified.json'))
        del model, gfc, frozen, extra, test
        torch.cuda.empty_cache()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    json_write(record, dict(revision=revision, sha256={str(p.relative_to(ROOT)): digest(p) for p in files}))
    print(f'Both datasets and NTU60 stream results verified: {record}', flush=True)
    if shutdown:
        os.sync()
        request_shutdown(SHUTDOWN)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    with (ROOT / 'work_dir' / f'{NAME}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.device, args.shutdown)


if __name__ == '__main__':
    main()
