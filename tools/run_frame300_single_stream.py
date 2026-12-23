"""Replay single-scale MVSA after the compact queue. No training or weight updates."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import run_frame300_mvsa_budget as budget
from tools import run_frame300_final_controls as controls
from tools import run_frame300_overnight as queue

fw, pc = budget.fw, budget.pc
probe = fw.probe


def load_single(job):
    folder = job.out / budget.NAME
    record = pc.read(folder / 'verified.json')['training']
    config, device, model, gfc, source = fw.load_backbone(job)
    base = job.out / fw.NAME / 'base_vsm'
    extra = folder / 'single_final'
    settings = record['settings']
    if (pc.read(extra / 'completed.json') != record or settings['source'] != source
            or settings['kernels'] != [5] or settings['width'] != 214):
        raise ValueError('Single-scale training source mismatch')
    hashes = dict(base=settings['base'], single=record['sha256'])
    pc.check_hash(base / 'weights.pt', hashes['base'])
    pc.check_hash(extra / 'weights.pt', hashes['single'])
    local = pc.load_weights(fw.VisibleEvidence(model.num_point, model.num_class), base / 'weights.pt')
    residual = pc.load_weights(budget.SingleScaleEvidence(model.num_class), extra / 'weights.pt')
    combined = fw.CombinedVSM(local, residual).to(device).eval()
    return config, device, model.eval(), gfc.to(device).eval(), source, combined, hashes


@torch.inference_mode()
def timing(model, modules, test, ids, device, amp):
    rows, traces = [], []
    limit = 1000 * (probe.TIMES[1] - probe.TIMES[0]) / probe.FPS
    with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        for gap in controls.GAPS:
            for t in (64, 80, 96):
                for mode in (*fw.MODES, 'fallback'):
                    elapsed = []
                    for i in range(120):
                        raw = test.raw_sample(ids[i % len(ids)])
                        torch.cuda.synchronize(device)
                        start = time.perf_counter()
                        sample, missing = controls.snapshot_with_flag(raw, t, gap)
                        chosen = ('forward' if missing else 'forward_vsm') if mode == 'fallback' else mode
                        batch = probe.batch_input([sample], device)
                        scores = probe.logits(model, modules, *batch, (chosen,))
                        prediction = scores.argmax(-1).item()
                        torch.cuda.synchronize(device)
                        duration = (time.perf_counter() - start) * 1000
                        if not 0 <= prediction < model.num_class or not torch.isfinite(scores).all():
                            raise ValueError('Invalid timed inference')
                        if i >= 20:
                            elapsed.append(duration)
                    p50, p95 = np.percentile(elapsed, [50, 95])
                    if not np.isfinite(elapsed).all() or min(elapsed) <= 0:
                        raise ValueError('Invalid latency')
                    traces.append(elapsed)
                    name = f'gap_{gap[0]}_{gap[1]-1}'
                    rows.append(dict(condition=name, frames_arrived=t, model=mode, executed=chosen,
                                     batch=1, updates=len(elapsed), p50_ms=p50, p95_ms=p95,
                                     budget_ms=limit, within_budget_pct=100*np.mean(np.array(elapsed) <= limit)))
                    print(f'{name} t={t} {mode}: P50 {p50:.2f}, P95 {p95:.2f} ms', flush=True)
    return rows, np.array(traces)


def measure(job):
    out = job.out / budget.NAME / 'stream_single'
    out.mkdir(exist_ok=True)
    config, device, model, gfc, source, combined, hashes = load_single(job)
    test, _ = fw.checked_test(config, job.out / 'windows.npz', test_samples=job.split_sizes['test'])
    files = controls.evaluate_rollback(out, config, device, model, gfc, source, test, combined, hashes)
    rows = budget.read_csv(out / 'fallback_stream.csv')
    with np.load(out / 'fallback_predictions.npz', allow_pickle=False) as data:
        ids, predictions, labels = data['indices'], data['results'], data['labels']
    if len(rows) != 15 or predictions.shape != (15, 1024, 4) or len(np.unique(ids)) != 1024:
        raise ValueError('Incomplete stream evaluation')
    np.testing.assert_array_equal(labels, np.asarray(test.label)[ids])
    for i, (row, pred) in enumerate(zip(rows, predictions)):
        gap = (None, *controls.GAPS)[i // len(probe.TIMES)]
        t = probe.TIMES[i % len(probe.TIMES)]
        active = gap is not None and gap[0] <= t - 1 < gap[1]
        if int(row['fallback_active']) != len(ids)*active or int(row['frames_arrived']) != t:
            raise ValueError('Invalid fallback trigger')
        np.testing.assert_array_equal(pred[:, 3], pred[:, 1 if active else 2])
        if gap is None or t <= gap[0]:
            np.testing.assert_array_equal(pred[:, 0], pred[:, 3])
        for j, key in enumerate(('interpolation', 'gfc', 'vsm', 'fallback')):
            np.testing.assert_allclose(float(row[key]), 100*np.mean(pred[:, j] == labels))
    latencies, traces = timing(model, (gfc, None, combined), test, ids, device, config['amp'])
    if traces.shape != (24, 100):
        raise ValueError('Incomplete latency test')
    fw.write_csv(out / 'latency.csv', latencies)
    np.save(out / 'latency_ms.npy', traces)
    fw.json_write(out / 'timing.json', dict(split=job.split_name, gpu=torch.cuda.get_device_name(device),
                  torch_version=str(torch.__version__), amp=config['amp'], warmup=20, stride=16,
                  scope='arrived XYZ and flags through CPU class ID, excludes capture and pose extraction'))
    files.extend(['latency.csv', 'latency_ms.npy', 'timing.json'])
    fw.json_write(out / 'verified.json', dict(weights=hashes, sha256={f: fw.digest(out/f) for f in files}))
    for f, checksum in pc.read(out / 'verified.json')['sha256'].items():
        pc.check_hash(out/f, checksum)
    print(f'Verified {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    import fcntl
    work = ROOT / 'work_dir'
    with (work/'stream_single.lock').open('a') as own, (work/'frame300_overnight.lock').open('a') as lock:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('Waiting for overnight queue. No training.', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.shutdown:
            fw.check_shutdown_command(fw.SHUTDOWN)
        queue.run(args.device, False, compact=True, finish_only=True)
        torch.cuda.set_device(args.device)
        for job in budget.experiments(args.device):
            print(f'Stream evaluation: {job.split_name}', flush=True)
            measure(job)
            torch.cuda.empty_cache()
        queue.run(args.device, args.shutdown, compact=True, finish_only=True)


if __name__ == '__main__':
    main()
