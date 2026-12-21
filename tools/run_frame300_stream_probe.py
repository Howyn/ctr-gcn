"""Evaluate frozen NTU60 models at fixed decision times using only arrived frames."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import ALIGNED_FRAMES, REFERENCE_JOINT, interpolate_xyz
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair, branch_inputs, classify_branch, token_fraction
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools import run_frame300_paper_controls as controls
from tools.run_frame300_baseline import configured_feeder, json_write, load_evaluation_model
from tools.run_frame300_parallel30 import backbone_config, experiments
from tools.run_frame_occlusion import write_csv

NAME = 'frame300_stream_probe'
TIMES = (32, 48, 64, 80, 96)
HISTORY = 64
GAP = (40, 70)  # Zero-based original frame indices, end excluded.
FPS = 30
MODES = ('li', 'forward', 'forward_vsm', 'bidirectional_vsm')


def features(received, missing):
    """Encode an arrived window and its synthetic loss flags. Never infer its duration from XYZ."""
    _, length, joints, actors = received.shape
    if not 0 < length <= HISTORY or missing.shape != (length,):
        raise ValueError('Invalid arrived window')
    source = np.arange(ALIGNED_FRAMES) % length
    visible = np.any(received != 0, axis=(0, 2))
    visible[missing] = False
    data = np.empty((9, ALIGNED_FRAMES, joints, actors), dtype=np.float32)
    xyz, relative, motion = data[:3], data[3:6], data[6:]
    xyz[:] = received[:, source]
    xyz *= visible[source, None, :]
    distances = np.zeros((ALIGNED_FRAMES, actors), np.float32)
    available = interpolate_xyz(xyz, visible[source], missing[source], source, distances=distances)
    repaired = distances.T > 0
    relative[:] = xyz - xyz[:, :, REFERENCE_JOINT:REFERENCE_JOINT + 1]
    motion[:, :-1] = (xyz[:, 1:] - xyz[:, :-1]) * (available[1:] & available[:-1])[:, None, :]
    motion[:, -1] = 0
    observed = np.zeros((actors, ALIGNED_FRAMES), dtype=bool)
    observed[:, :length] = visible.T
    hidden = missing[None, :] & visible.any(axis=0)[:, None]
    gate = np.float32(np.count_nonzero(hidden & ~repaired[:, :length]) / max(1, np.count_nonzero(hidden)))
    return data, repaired, observed, gate


def snapshot(raw, received_count, gap):
    start = max(0, received_count - HISTORY)
    times = np.arange(start, received_count)
    missing = np.zeros(len(times), bool) if gap is None else (times >= gap[0]) & (times < gap[1])
    return features(raw[:, start:received_count], missing)


def batch_input(samples, device):
    return tuple(torch.from_numpy(np.stack(items)).to(device) for items in zip(*samples))


def logits(model, modules, data, repaired, observed, gate, modes):
    base, tokens, original = branch_inputs(model, data)
    gfc_forward, gfc_bidir, vsm = modules

    def classify(x):
        return classify_branch(model, base, x, data.shape[-1])

    weight = token_fraction(repaired, tokens)
    result = {}
    if 'li' in modes:
        result['li'] = classify(original)
    if 'forward' in modes or 'forward_vsm' in modes:
        forward = classify(gfc_forward(tokens, original, weight))
        if 'forward' in modes:
            result['forward'] = forward
    if 'forward_vsm' in modes or 'bidirectional_vsm' in modes:
        evidence = gate[:, None] * vsm(data, observed).float()
        if 'forward_vsm' in modes:
            result['forward_vsm'] = forward + evidence
        if 'bidirectional_vsm' in modes:
            result['bidirectional_vsm'] = classify(gfc_bidir(tokens, original, weight)) + evidence
    return torch.stack([result[m] for m in modes], dim=1)


def evaluate(model, modules, feeder, ids, config, device, *, modes=MODES):
    labels = np.asarray(feeder.label)[ids]
    rows, predictions = [], []
    for condition, gap in (('clean', None), ('gap_40_to_69', GAP)):
        for t in TIMES:
            outputs = []
            for start in range(0, len(ids), config['test_batch_size']):
                selected = ids[start:start + config['test_batch_size']]
                batch = batch_input([snapshot(feeder.raw_sample(i), t, gap) for i in selected], device)
                pred = logits(model, modules, *batch, modes).argmax(-1).cpu().numpy()
                outputs.append(pred)
            pred = np.concatenate(outputs)
            if (gap is None or t <= gap[0]) and not np.all(pred == pred[:, :1]):
                raise RuntimeError('Compensation should preserve predictions before any missing frame')
            predictions.append(pred)
            for j, mode in enumerate(modes):
                right = pred[:, j] == labels
                base = pred[:, 0] == labels
                rows.append(dict(condition=condition, frames_arrived=t, model=mode, samples=len(ids),
                                 top1=100 * right.mean(), vs_li_pp=100 * (right.mean() - base.mean()),
                                 fixes=int((right & ~base).sum()), breaks=int((~right & base).sum())))
            print(f'{condition}, t={t}: ' + ' '.join(
                f'{m} {r["top1"]:.2f}%' for m, r in zip(modes, rows[-len(modes):])), flush=True)
    return rows, np.stack(predictions)


def latency(model, modules, feeder, ids, device, *, modes=MODES):
    rows = []
    budget = (TIMES[1] - TIMES[0]) * 1000 / FPS
    for t in (64, 80):
        rows.extend(time_updates(model, modules, feeder, ids, device, t, budget, modes=modes))
    return rows


def time_updates(model, modules, feeder, ids, device, t, budget, *, modes=MODES):
    rows = []
    for mode in modes:
        samples = []
        for step in range(120):
            raw = feeder.raw_sample(ids[step % len(ids)])
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            batch = batch_input([snapshot(raw, t, GAP)], device)
            prediction = logits(model, modules, *batch, (mode,)).argmax(-1).cpu().item()
            torch.cuda.synchronize(device)
            if step >= 20:
                samples.append((time.perf_counter() - start) * 1e3)
            if prediction < 0:
                raise RuntimeError('Invalid prediction')
        p50, p95 = np.percentile(samples, [50, 95])
        rows.append(dict(model=mode, frames_arrived=t, batch=1, updates=len(samples), p50_ms=p50, p95_ms=p95,
                         budget_ms=budget, within_budget_pct=100 * np.mean(np.array(samples) <= budget)))
        print(f't={t}, {mode}: p50={p50:.1f} ms, p95={p95:.1f} ms, update budget={budget:.1f} ms', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--samples', type=int, default=1024, help='0 evaluates all eligible clips')
    parser.add_argument('--out', type=Path, help='Optional new directory for the probe results')
    args = parser.parse_args()
    if args.samples < 0:
        parser.error('--samples must be nonnegative')
    torch.cuda.set_device(args.device)
    job = next(experiments(args.device))
    config = backbone_config(job, 'parallel_mamba')
    paths, source = controls.inspect(job)
    control_dir = controls.destination(job)
    receipt = controls.read(control_dir / 'verified.json')
    for f in ('forward.pt', 'settings.json'):
        controls.check_hash(control_dir / f, receipt['sha256'][f])
    if controls.read(control_dir / 'settings.json')['source'] != source:
        raise ValueError('Single-direction control was trained from different archived inputs')
    forward = control_dir / 'forward.pt'
    model, device = load_evaluation_model(config, paths['parallel_mamba'])
    modules = (
        controls.load_weights(BidirectionalGapRepair(model.temporal_branch, use_reverse=False), forward),
        controls.load_weights(BidirectionalGapRepair(model.temporal_branch), paths['gap_repair']),
        controls.load_weights(VisibleEvidence(model.num_point, model.num_class).to(device),
                              paths['visible_evidence']),
    )
    feeder = configured_feeder(config, 'test')
    if feeder.split != 'test' or len(feeder) != job.split_sizes['test']:
        raise ValueError('Unexpected test split')
    eligible = np.flatnonzero(controls.lengths(feeder) >= TIMES[-1])
    if not len(eligible):
        raise ValueError('No clip covers every decision time')
    ids = eligible if not args.samples or args.samples >= len(eligible) else np.sort(
        np.random.default_rng(2026).choice(eligible, args.samples, replace=False))
    out = args.out or job.out.with_name(f'{NAME}_{args.samples or "all"}')
    out.mkdir(exist_ok=False)
    print(f'{len(ids)}/{len(eligible)} eligible clips from {len(feeder)} test samples. Output {out}', flush=True)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        rows, predictions = evaluate(model, modules, feeder, ids, config, device)
        timing = latency(model, modules, feeder, ids, device)
    write_csv(out / 'accuracy.csv', rows)
    write_csv(out / 'latency.csv', timing)
    np.savez_compressed(out / 'predictions.npz', indices=ids, labels=np.asarray(feeder.label)[ids],
                        times=TIMES, modes=MODES, predictions=predictions)
    json_write(out / 'settings.json', dict(
        revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source=source, forward_sha256=receipt['sha256']['forward.pt'], split=job.split_name,
        history=HISTORY, gap=list(GAP), times=list(TIMES), fps=FPS, sampling_seed=2026,
        eligible=len(eligible), samples=len(ids), total=len(feeder), gpu=torch.cuda.get_device_name(device),
        first_prediction_frame=TIMES[0], amp=config['amp'],
        timing_scope='arrived XYZ window to class prediction; excludes skeleton tracking and capture'))
    print(f'Finished. Results: {out}', flush=True)


if __name__ == '__main__':
    main()
