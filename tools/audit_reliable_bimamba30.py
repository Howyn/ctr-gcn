"""Read-only inference audit of the two reliable_bimamba30_full students."""

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_reliable_bimamba import inputs
from tools import run_reliable_bimamba30 as exp
from tools.run_frame300_baseline import json_write

LEVELS = exp.FRAME_COUNTS
SEEDS = (2026, 2027, 2028)
# Only the original six test conditions are subjected to inference interventions.
VARIANTS = ('full', 'no_repair', 'no_visible', 'neither', 'uniform_repair', 'uniform_both')
REPLAY_TOL_PP = .05
PROBES = 128
TASKS = ([('frames', n, SEEDS[0]) for n in LEVELS]
         + [('frames', n, seed) for seed in SEEDS[1:] for n in LEVELS[1:]]
         + [('percent', n, SEEDS[0]) for n in LEVELS[1:]])


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_table(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fingerprint_split(feeder):
    """Match exact ordered XYZ content, independently of labels and sample IDs."""
    hashes = set()
    lengths, origins = [], []
    for i in range(len(feeder)):
        raw = feeder.raw_sample(i)
        if raw.shape != (3, 300, 25, 2) or not np.isfinite(raw).all():
            raise ValueError(f'Invalid XYZ: {feeder.split} index {i}')
        xyz = np.ascontiguousarray(raw.transpose(1, 3, 2, 0), dtype='<f4')
        present = np.any(xyz != 0, axis=(2, 3))
        length = int(np.flatnonzero(present.any(axis=1))[-1]) + 1
        lengths.append(length)
        first = np.flatnonzero(present[:, 0])
        origins.append(int(first[0]) if first.size else -1)
        clip = xyz[:length].copy()
        clip[clip == 0] = 0  # Canonicalize negative zero.
        hashes.add(hashlib.sha256(clip).digest())
        if (i + 1) % 20000 == 0:
            print(f'  {feeder.split} fingerprints {i+1}/{len(feeder)}')
    return hashes, np.asarray(lengths), np.asarray(origins)


def windows_for(lengths, protocol, level, seed, saved=None):
    if protocol == 'frames':
        starts = exp.window_starts(len(lengths), level, seed)
        if saved is not None:
            np.testing.assert_array_equal(starts, saved)
            starts = saved
        return starts, np.full_like(lengths, level)
    if protocol != 'percent' or level not in LEVELS[1:]:
        raise ValueError('Invalid secondary condition')
    # Nearest integer, half up. Do not delete the last trace of a one-frame clip.
    counts = np.minimum(lengths - 1, np.maximum(1, (lengths * level + 50) // 100))
    starts = np.random.default_rng(np.random.SeedSequence([seed, level])).integers(0, lengths - counts + 1)
    return starts, counts


def hidden_mask(length, start, count):
    mask = np.zeros(length, dtype=bool)
    mask[np.arange(start, start + count) % length] = True
    return mask


def replace_hidden(raw, hidden, rng):
    altered = raw.copy()
    idx = np.flatnonzero(hidden)
    # Change even missing actor slots inside the removed region. Keep padding intact.
    altered[:, idx] = rng.uniform(1, 3, size=(3, len(idx), 25, 2))
    return altered


def reanchor(raw, hidden):
    # Sensitivity check on already translated data. Re-center only real slots.
    shifted = raw.copy()
    present = np.any(raw != 0, axis=(0, 2))
    kept = present[:len(hidden)] & ~hidden[:, None]
    if kept.any():
        actor = 0 if kept[:, 0].any() else 1
        first = np.flatnonzero(kept[:, actor])[0]
        offset = raw[:, first, 1, actor]
        shifted -= offset[:, None, None, None] * present[None, :, None, :]
    return shifted


class Cases(Dataset):
    def __init__(self, test, lengths, starts, counts, ratio=False, recenter=False, indices=None):
        self.test, self.lengths, self.starts, self.counts = test, lengths, starts, counts
        self.ratio, self.recenter = ratio, recenter
        self.indices = np.arange(len(test)) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        raw = self.test.raw_sample(i)
        start, count = int(self.starts[i]), int(self.counts[i])
        if self.recenter:
            raw = reanchor(raw, hidden_mask(self.lengths[i], start, count))
        return (*inputs(raw, start, count, original_window=self.ratio), int(self.test.label[i]), i)


def probe_inputs(cases, indices, seed):
    rng = np.random.default_rng(seed)
    for i in indices:
        raw = cases.test.raw_sample(i)
        length = cases.lengths[i]
        start, count = int(cases.starts[i]), int(cases.counts[i])
        hidden = hidden_mask(length, start, count)
        a = inputs(raw, start, count, original_window=cases.ratio)
        b = inputs(replace_hidden(raw, hidden, rng), start, count, original_window=cases.ratio)
        for name, left, right in zip(('9ch', 'observed', 'confidence'), a, b):
            if not np.array_equal(left, right):
                raise ValueError(f'Hidden-coordinate dependence: index={i} {start=} {count=} {name}')
        observed = np.any(raw != 0, axis=(0, 2)).T
        observed[:, np.flatnonzero(hidden)] = False
        np.testing.assert_array_equal(a[1], observed)
        # Independently check real anchors and every repeated XYZ copy.
        xyz = a[0][:3]
        np.testing.assert_array_equal(xyz, xyz[:, np.arange(300) % length])
        for m in range(2):
            anchors = np.flatnonzero(observed[m])
            np.testing.assert_array_equal(xyz[:, anchors, :, m], raw[:, anchors, :, m].astype(xyz.dtype))
            targets = np.flatnonzero(hidden)
            if not anchors.size:
                if xyz[..., m].any():
                    raise ValueError('Unobserved actor contributed coordinates.')
                continue
            inside = (targets > anchors[0]) & (targets < anchors[-1])
            if xyz[:, targets[~inside], :, m].any():
                raise ValueError('Unbounded gap was filled.')
            ids = targets[inside]
            if ids.size:
                right = np.searchsorted(anchors, ids)
                lo, hi = anchors[right - 1], anchors[right]
                w = ((ids - lo) / (hi - lo))[None, :, None]
                track = raw[..., m]
                expected = track[:, lo] * (1 - w) + track[:, hi] * w
                np.testing.assert_allclose(xyz[..., m][:, ids], expected, atol=2e-6, rtol=1e-5)
        yield a, b


def stack_inputs(items, device):
    return tuple(torch.from_numpy(np.stack(values)).to(device) for values in zip(*items))


@torch.inference_mode()
def check_perturbations(model, cases, device, seed):
    indices = np.random.default_rng(seed).choice(len(cases), min(PROBES, len(cases)), replace=False)
    pairs = list(probe_inputs(cases, indices, seed))
    flips, max_abs = 0, 0.
    for k in range(0, len(pairs), exp.BATCH):
        a, b = zip(*pairs[k:k + exp.BATCH])
        with torch.autocast('cuda', enabled=device.type == 'cuda'):
            x = model(*stack_inputs(a, device)).float()
            y = model(*stack_inputs(b, device)).float()
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError('Nonfinite perturbation output')
        flips += int((x.argmax(1) != y.argmax(1)).sum())
        max_abs = max(max_abs, float((x - y).abs().max()))
    return dict(probed=len(pairs), input_mismatches=0, prediction_flips=flips, max_abs_logit_delta=max_abs)


def interventions(model, x, observed, trust):
    # Share the expensive feature paths. Keep the visible input mask in every variant.
    base = model.pooled_features(x, None)
    repaired = model.pooled_features(x, trust)
    unit = torch.ones_like(trust)
    uniform = model.pooled_features(x, unit)
    visible = model.visible(x, observed)
    delta = model.visible_weight(observed, trust)[:, None] * visible
    low = model.visible_weight(observed, unit)[:, None] * visible
    def classify(pooled):
        return model.fc(model.drop_out(pooled))
    return dict(full=classify(repaired + delta), no_repair=classify(base + delta),
                no_visible=classify(repaired), neither=classify(base),
                uniform_repair=classify(uniform + delta), uniform_both=classify(uniform + low))


@torch.inference_mode()
def predict(model, dataset, device, variants=False, workers=1):
    outputs = {key: [] for key in (VARIANTS if variants else ('full',))}
    hidden = []
    batches = exp.loader(dataset, 1, workers=workers)
    for step, (x, obs, trust, target, index) in enumerate(batches):
        pos = step * exp.BATCH
        wanted = dataset.indices[pos:pos + len(index)]
        np.testing.assert_array_equal(index.numpy(), wanted)
        np.testing.assert_array_equal(target.numpy(), np.asarray(dataset.test.label)[wanted])
        empty = ~obs.any(dim=(1, 2))
        hidden.append(empty.numpy())
        if empty.any() and (x[empty].any() or trust[empty].any()):
            raise ValueError('Fully hidden sample has nonzero input or confidence.')
        x, obs, trust = (v.to(device, non_blocking=True) for v in (x, obs, trust))
        with torch.autocast('cuda', enabled=device.type == 'cuda'):
            if variants:
                scores = interventions(model, x, obs, trust)
                if step == 0:
                    native = model(x, obs, trust)
                    torch.testing.assert_close(scores['full'], native, atol=.002, rtol=.002)
            else:
                scores = {'full': model(x, obs, trust)}
        stacked = torch.stack([scores[key] for key in outputs])
        if not torch.isfinite(stacked).all():
            raise ValueError('Nonfinite evaluation score.')
        for key, values in zip(outputs, stacked.argmax(2).cpu().numpy()):
            outputs[key].append(values)
        if (step + 1) % 400 == 0:
            print(f'  {pos+len(index)}/{len(dataset)}')
    return {k: np.concatenate(v) for k, v in outputs.items()}, np.concatenate(hidden)


def summarize_predictions(predictions, labels):
    full = predictions['full'] == labels
    rows = {}
    for name, pred in predictions.items():
        correct = pred == labels
        fixed = int((full & ~correct).sum())
        broken = int((~full & correct).sum())
        rows[name] = dict(top1=100 * int(correct.sum()) / len(labels), correct=int(correct.sum()),
                          full_fixed=fixed, full_broken=broken, full_minus_variant_pp=100 * (fixed-broken)/len(labels))
    return rows

def condition(job, model, device, test, lengths, origins, saved, protocol, level, seed, out, workers):
    key = f'{protocol}_{level}_{seed}'
    path = out / (key + '.json')
    archive = out / (key + '.npz')
    primary = protocol == 'frames' and seed == SEEDS[0]
    starts, counts = windows_for(lengths, protocol, level, seed, saved[level] if primary else None)
    if path.exists():
        row = read_json(path)
        if row['predictions_sha256'] != exp.digest(archive):
            raise ValueError(f'Changed paired predictions: {archive}')
        with np.load(archive, allow_pickle=False) as data:
            for field, vector in [('starts', starts), ('counts', counts), ('labels', test.label)]:
                np.testing.assert_array_equal(data[field], vector)
            results = summarize_predictions({v: data[v] for v in (VARIANTS if primary else ('full',))},
                                            np.asarray(test.label))
            if results != row['results']:
                raise ValueError(f'Stale scores in {path}')
        print(f'  Reusing verified predictions {key}')
        return row
    print(f'{job.split_name} {key} ({len(test)} samples)')
    tick = time.monotonic()
    cases = Cases(test, lengths, starts, counts, ratio=protocol == 'percent')
    probes = {}
    if level and (primary or cases.ratio):
        probes = check_perturbations(model, cases, device, seed + level)
    preds, hidden = predict(model, cases, device, variants=primary, workers=workers)
    labels = np.asarray(test.label)
    results = summarize_predictions(preds, labels)
    covered = (origins >= 0) & (((origins - starts) % lengths) < counts)
    idx = np.flatnonzero(covered & ~hidden)
    recenter = {}
    extra = {}
    if primary and len(idx):
        # Translate to a still-visible joint only for clips whose original reference was masked.
        sub = Cases(test, lengths, starts, counts, recenter=True, indices=idx)
        shifted, hidden_after = predict(model, sub, device, workers=workers)
        if hidden_after.any():
            raise ValueError('Re-centering changed visibility unexpectedly.')
        old = preds['full'][idx]
        new = shifted['full']
        recenter = dict(samples=len(idx), original_top1=100 * float((old == labels[idx]).mean()),
                        recentered_top1=100 * float((new == labels[idx]).mean()),
                        prediction_changes=int((old != new).sum()))
        extra = dict(recentered_index=idx, recentered_prediction=new)
    np.savez_compressed(archive, starts=starts, counts=counts, lengths=lengths, labels=labels,
                        hidden=hidden, **preds, **extra)
    row = dict(protocol=protocol, level=level, seed=seed, samples=len(labels), results=results,
               fully_hidden=int(hidden.sum()), hidden_correct=int((hidden & (preds['full'] == labels)).sum()),
               hidden_classes=np.unique(preds['full'][hidden]).tolist(),
               wraps=int((((starts % lengths) + counts > lengths) & (counts < lengths)).sum()),
               mean_lost_frames=float(np.minimum(counts, lengths).mean()),
               mean_lost_pct=100 * float((np.minimum(counts, lengths) / lengths).mean()),
               probes=probes, reanchor=recenter, predictions_sha256=exp.digest(archive))
    if primary:
        ref = read_json(job.out.parent / 'reliable_bimamba30_full' / f'frames_{level}.json')['row']
        if ref['samples'] != len(labels) or ref['frames'] != level:
            raise ValueError('Unexpected reference condition')
        row.update(saved_top1=ref['top1'], replay_delta_pp=results['full']['top1'] - ref['top1'],
                   saved_fully_hidden=ref['fully_hidden'])
    json_write(path, row)
    print(f"  Top-1 {results['full']['top1']:.3f}%, fully hidden {row['fully_hidden']}, "
          f"elapsed {time.monotonic()-tick:.1f}s")
    return row


def load_source(job, device):
    src = job.out.parent / 'reliable_bimamba30_full'
    settings = read_json(src / 'settings.json')
    config = exp.backbone_config(job, 'ctrgcn')
    expected = dict(split=job.split_name, variant='full', seed=config['seed'], epochs=30,
                    frames=list(LEVELS), mask_seed=SEEDS[0], mask_policy='all_copies',
                    batch=32, model_args=config['model_args'], kd_weight=.25, temperature=2.,
                    schedule=[dict(epoch=i, lr=list(exp.schedule(i)), sampling=list(exp.training_probabilities(i)))
                              for i in range(1, 31)])
    if any(settings[k] != v for k, v in expected.items()):
        raise ValueError(f'Incompatible experiment settings: {src}')
    scores = exp.verify(src, settings)
    checkpoint = src / 'epoch30.pt'
    checkpoint_hash = exp.digest(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['epoch'] != 30 or saved['settings'] != settings:
        raise ValueError('Wrong full student or training settings.')
    model = exp.Model(variant='full', **config['model_args'])
    model.load_state_dict(saved['model'], strict=True)
    model.to(device).eval()
    print(f'{job.split_name}: verifying trained student, windows and archive', flush=True)
    if (exp.digest(job.out / 'windows.npz') != settings['windows_sha256']
            or exp.digest(job.data, show_progress=True) != settings['data_sha256']):
        raise ValueError('Data/window checksum mismatch.')
    for level in LEVELS:
        entry = read_json(src / f'frames_{level}.json')
        if (entry['settings'] != settings or entry['checkpoint'] != checkpoint_hash
                or scores[f'frames_{level}'] != entry['row']['top1']):
            raise ValueError(f'Inconsistent saved reference at {level}.')
    return model, config, settings, scores


def zero_control(model, device, labels):
    n = exp.BATCH
    with torch.inference_mode(), torch.autocast('cuda', enabled=device.type == 'cuda'):
        z = model(torch.zeros(n, 9, 300, 25, 2, device=device),
                  torch.zeros(n, 2, 300, dtype=torch.bool, device=device),
                  torch.zeros(n, 2, 300, 3, device=device))
    if not torch.isfinite(z).all():
        raise ValueError('Nonfinite all-zero output')
    classes = z.argmax(1).cpu().numpy()
    return dict(predicted_classes=np.unique(classes).tolist(), constant_class=int(classes[0]),
                max_logit_spread=float((z - z[0]).abs().max()),
                constant_top1=100 * float((labels == classes[0]).mean()))


def make_summary(rows):
    result = []
    for protocol, seed in [('frames', s) for s in SEEDS] + [('percent', SEEDS[0])]:
        entries = {r['level']: r for r in rows if (r['protocol'], r['seed']) == (protocol, seed)}
        for name in (VARIANTS if protocol == 'frames' and seed == SEEDS[0] else ('full',)):
            values = [entries[n]['results'][name]['top1'] for n in LEVELS[1:]]
            clean = rows[0]['results'][name]['top1']
            result.append(dict(protocol=protocol, seed=seed, model=name, clean=clean,
                               **{f'level_{n}': v for n, v in zip(LEVELS[1:], values)},
                               mean=mean(values)))
    return result


def report(job, out, rows, audit):
    table = make_summary(rows)
    full = table[0]['mean']
    warnings = []
    if audit['duplicate_xyz'] or audit['overlapping_ids']:
        warnings.append('train_test_overlap')
    z = audit['zero']
    if len(z['predicted_classes']) != 1:
        warnings.append('zero_input_not_constant')
    details = []
    for row in rows:
        if (abs(row.get('replay_delta_pp', 0)) > REPLAY_TOL_PP
                or row.get('saved_fully_hidden', row['fully_hidden']) != row['fully_hidden']):
            warnings.append(f"replay_{row['level']}")
        if row['probes'].get('prediction_flips', 0):
            warnings.append('perturbed_prediction_changed')
        if set(row['hidden_classes']) - {z['constant_class']}:
            warnings.append('hidden_prediction_changed')
        for name, scores in row['results'].items():
            details.append(dict(protocol=row['protocol'], level=row['level'], seed=row['seed'],
                                model=name, samples=row['samples'], **scores))
    write_table(out / 'summary.csv', table)
    write_table(out / 'paired.csv', details)
    json_write(out / 'audit.json', dict(checks=audit, rows=rows, warnings=warnings))
    lines = [job.split_name, f"train={audit['train']} test={audit['test']} "
             f"exact_XYZ_overlap={audit['duplicate_xyz']} ID_overlap={audit['overlapping_ids']}",
             f"zero_input classes={z['predicted_classes']} constant_top1={z['constant_top1']:.4f}% "
             f"max_logit_spread={z['max_logit_spread']:.6g}",
             f"saved_mean={audit['saved_mean']:.4f}% replay_mean={full:.4f}% "
             f"max_replay_difference_pp={max(abs(r.get('replay_delta_pp', 0)) for r in rows):.5f}",
             'protocol seed variant clean 10 20 30 40 50 mean full_minus_variant_pp']
    for row in table:
        data = ' '.join(f'{x:.3f}' for x in list(row.values())[3:])
        diff = f"{full-row['mean']:+.3f}" if row['model'] != 'full' else '-'
        lines.append(f"{row['protocol']} {row['seed']} {row['model']} {data} {diff}")
    probes = [r['probes'] for r in rows if r['probes']]
    lines.extend([f"hidden_XYZ_probes={sum(p['probed'] for p in probes)} input_mismatches=0 "
                  f"top1_flips={sum(p['prediction_flips'] for p in probes)} "
                  f"max_logit_delta={max(p['max_abs_logit_delta'] for p in probes):.6g}",
                  'level replay_diff_pp fully_hidden hidden_correct wraps mean_lost_pct '
                  'reanchor_n before_pct after_pct prediction_changes'])
    for r in rows[:len(LEVELS)]:
        a = r['reanchor']
        sensitivity = (f"{a['samples']} {a['original_top1']:.3f} {a['recentered_top1']:.3f} "
                       f"{a['prediction_changes']}" if a else '0 - - -')
        lines.append(f"{r['level']} {r['replay_delta_pp']:+.4f} {r['fully_hidden']} {r['hidden_correct']} "
                     f"{r['wraps']} {r['mean_lost_pct']:.2f} {sensitivity}")
    lines.append('warnings=' + (','.join(sorted(set(warnings))) or 'none'))
    return '\n'.join(lines)


def audit_job(job, device, work, workers):
    out = work / ('ntu120_xset' if job.ntu120_xset else 'ntu60_xsub')
    out.mkdir(exist_ok=True)
    src = job.out.parent / 'reliable_bimamba30_full'
    model, config, settings, saved = load_source(job, device)
    manifest = dict(source=settings, completed_sha256=exp.digest(src / 'completed.json'),
                    script_sha256=exp.digest(Path(__file__)), seeds=list(SEEDS),
                    code=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu')
    receipt = out / 'source.json'
    if receipt.exists() and read_json(receipt) != manifest:
        raise ValueError(f'Incompatible audit inputs. Use another --out, keeping {out} intact.')
    json_write(receipt, manifest)
    print('Checking exact XYZ duplicates across train/test, without loading both splits into RAM.')
    train = exp.configured_feeder(config, 'train')
    if train.split != 'train' or len(train) != job.split_sizes['train']:
        raise ValueError('Wrong training split')
    train_hash, _, _ = fingerprint_split(train)
    names = set(train.sample_name)
    del train
    gc.collect()
    test, windows = exp.checked_windows(job, config, job.out / 'windows.npz')
    test_hash, lengths, origins = fingerprint_split(test)
    overlap = sorted(v.hex() for v in train_hash & test_hash)
    audit = dict(train=job.split_sizes['train'], test=len(test), duplicate_xyz=len(overlap),
                 duplicate_hashes=overlap, overlapping_ids=len(names.intersection(test.sample_name)),
                 zero=zero_control(model, device, np.asarray(test.label)), saved_mean=saved['occluded_mean'])
    json_write(out / 'checks.json', audit)
    rows = [condition(job, model, device, test, lengths, origins, windows, protocol, n, seed, out, workers)
            for protocol, n, seed in TASKS]
    return report(job, out, rows, audit)


def run(args):
    if args.shutdown:
        exp.check_shutdown_command(exp.SHUTDOWN)
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda', args.device)
    reports = ['Inference only. 30-epoch student, progressive synthetic gaps + clean-teacher distillation.',
               'frames = fixed count in aligned prefix, all copies. percent = original time, no wrap.',
               'All rows use bounded interpolation. Single training seed. Interventions are not retrained controls.',
               'uniform_repair = unit repair confidence; uniform_both also fixes visible weight to 0.15.',
               'XYZ probes start AFTER archive preprocessing. Reanchor is a sensitivity check on affected clips.']
    outputs = {}
    jobs = list(exp.experiments(args.device))
    for job in jobs:
        src = job.out.parent / 'reliable_bimamba30_full'
        for path in (job.data, job.out / 'windows.npz', src / 'completed.json', src / 'epoch30.pt'):
            if not path.is_file():
                raise FileNotFoundError(path)
    for job in jobs:
        reports.append(audit_job(job, device, args.out, args.workers))
        gc.collect()
        torch.cuda.empty_cache()
    summary = args.out / 'REPORT.txt'
    temp = summary.with_suffix('.tmp')
    temp.write_text('\n\n'.join(reports) + '\n', encoding='utf-8')
    temp.replace(summary)
    for split in ('ntu60_xsub', 'ntu120_xset'):
        folder = args.out / split
        for name in ('source.json', 'checks.json', 'audit.json', 'summary.csv', 'paired.csv'):
            outputs[f'{split}/{name}'] = exp.digest(folder / name)
        rows = read_json(folder / 'audit.json')['rows']
        if ([(r['protocol'], r['level'], r['seed']) for r in rows] != TASKS
                or any(set(r['results']) != set(VARIANTS) for r in rows[:len(LEVELS)])):
            raise ValueError(f'Incomplete results in {folder}')
        for row in rows:
            name = f"{row['protocol']}_{row['level']}_{row['seed']}"
            outputs[f'{split}/{name}.npz'] = row['predictions_sha256']
            outputs[f'{split}/{name}.json'] = exp.digest(folder / (name + '.json'))
    outputs[summary.name] = exp.digest(summary)
    completion = args.out / 'completed.json'
    if any(exp.digest(args.out / name) != value for name, value in outputs.items()):
        raise RuntimeError('Output verification failed.')
    json_write(completion, outputs)
    if read_json(completion) != outputs:
        raise RuntimeError('Completion manifest mismatch.')
    print(summary.read_text(encoding='utf-8'), flush=True)
    print(f'Audit finished. Review warnings and sensitivity before using scores. Saved: {summary}', flush=True)
    if args.shutdown:
        os.sync()
        print('Reports verified. Requesting AutoDL shutdown.', flush=True)
        exp.request_shutdown(exp.SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--out', type=Path, default=ROOT / 'work_dir' / 'reliable_bimamba30_audit_v1')
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or args.workers < 0 or args.device < 0:
        parser.error('Requires Linux CUDA and nonnegative device and worker counts.')
    import fcntl

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'work_dir' / 'reliable_bimamba30.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A BiMamba run or audit is already active.')
        if (args.out / 'completed.json').exists():
            parser.error(f'Already completed: {args.out}. No shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
