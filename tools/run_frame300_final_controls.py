"""Compare equally trained GFC and CNN adapters and evaluate a fixed live fallback."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, InterpolatedFrames
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair, branch_inputs, classify_branch, token_fraction
from model.ctrgcn_multiscale_evidence import MultiscaleEvidence
from model.ctrgcn_visible_evidence import VisibleEvidence
from model.frame300_conv_adapter import TemporalAdapter
from tools import run_frame300_forward_vsm as forward
from tools import run_frame300_gap_repair as repair
from tools import run_frame300_paper_controls as controls
from tools import run_frame300_stream_probe as probe
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, configured_feeder, json_write
from tools.run_frame300_parallel15 import checked_test, fitted_branch
from tools.run_frame300_parallel30 import experiments
from tools.run_frame_occlusion import write_csv

NAME = 'frame300_final_controls'
MODELS = ('interpolation', 'cnn', 'gfc_random_init', 'gfc_archived')
# End indices are exclusive. The second interval changes both the start and duration.
GAPS = (probe.GAP, (52, 88))


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


@torch.inference_mode()
def score_adapters(model, arms, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                        num_workers=config['num_worker'], pin_memory=device.type == 'cuda')
    rows = []
    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for step, (data, label, _, distances) in enumerate(loader, 1):
            data, label, distances = (x.to(device, non_blocking=True) for x in (data, label, distances))
            base, tokens, original = branch_inputs(model, data)
            weights = token_fraction(distances > 0, tokens)
            features = [original, *(arm(tokens, original, weights) for arm in arms)]
            logits = torch.stack([classify_branch(model, base, x, data.shape[-1]) for x in features], dim=1)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite scores')
            predictions = logits.argmax(-1)
            if not dataset.count and not torch.equal(predictions, predictions[:, :1].expand_as(predictions)):
                raise ValueError('The residual branches changed a clean prediction')
            rows.append((predictions == label[:, None]).cpu().numpy())
            if step % 150 == 0:
                print(f'  {min(step * config["test_batch_size"], len(dataset))}/{len(dataset)} samples', flush=True)
    hits = np.concatenate(rows)
    if len(hits) != len(dataset):
        raise ValueError('Incomplete evaluation')
    result = {name: float(100 * hits[:, i].mean()) for i, name in enumerate(MODELS)}
    for index in (2, 3):
        cnn, gfc = hits[:, 1], hits[:, index]
        prefix = MODELS[index]
        result.update({f'{prefix}_fixed_vs_cnn': int((gfc & ~cnn).sum()),
                       f'{prefix}_broken_vs_cnn': int((~gfc & cnn).sum()),
                       f'{prefix}_vs_cnn_pp': result[prefix] - result['cnn']})
    return result


def train_controls(job, out, config, device, model, gfc, source, test, windows):
    torch.manual_seed(config['seed'])
    channels = model.temporal_branch.project.in_features
    cnn = TemporalAdapter(channels, parameter_count(gfc)).to(device)
    torch.manual_seed(config['seed'])
    random_gfc = BidirectionalGapRepair(model.temporal_branch, use_reverse=False)
    random_gfc.norm.reset_parameters()
    random_gfc.mamba = type(random_gfc.mamba)(
        d_model=channels, d_state=16, d_conv=4, expand=2, use_fast_path=True).to(device)
    sizes = dict(zip(MODELS[1:], map(parameter_count, (cnn, random_gfc, gfc))))
    if sizes['gfc_random_init'] != sizes['gfc_archived'] or not (
            sizes['gfc_archived'] <= sizes['cnn'] <= 1.01 * sizes['gfc_archived']):
        raise ValueError(f'Unexpected parameter budgets: {sizes}')
    common = dict(source=source, seed=config['seed'], epochs=repair.REPAIR_EPOCHS,
                  lr=repair.LEARNING_RATE, weight_decay=repair.WEIGHT_DECAY, batch=config['batch_size'])
    print(f'{job.split_name}: parameter counts {sizes}', flush=True)

    def fit(branch):
        train = configured_feeder(config, 'train')
        if train.split != 'train' or len(train) != job.split_sizes['train']:
            raise ValueError('Unexpected training split')
        model.eval().requires_grad_(False)
        repair.train(model, branch, repair.RepairTrainingPairs(train), config, device)

    cnn, c = fitted_branch(out / 'cnn', cnn, dict(common, parameters=sizes['cnn']), lambda: fit(cnn))
    random_gfc, r = fitted_branch(out / 'gfc_random_init', random_gfc,
                                  dict(common, parameters=sizes['gfc_random_init']), lambda: fit(random_gfc))
    settings = dict(common, counts=sizes, cnn_sha256=c['sha256'], random_gfc_sha256=r['sha256'])
    settings_path = out / 'control_settings.json'
    if settings_path.exists() and controls.read(settings_path) != settings:
        raise ValueError(f'Different evaluation inputs: {settings_path}')
    json_write(settings_path, settings)
    rows = []
    for count in FRAME_COUNTS:
        cache = out / f'control_frames_{count}.json'
        if cache.exists():
            row = controls.read(cache)
        else:
            print(f'{job.split_name}: matched control, {count} missing frames.', flush=True)
            dataset = InterpolatedFrames(test, windows[count], count, include_distances=True)
            row = dict(frames=count, samples=len(dataset),
                       **score_adapters(model, (cnn, random_gfc, gfc), dataset, config, device))
            json_write(cache, row)
        if row['frames'] != count or row['samples'] != len(test):
            raise ValueError('Invalid control result')
        rows.append(row)
    write_csv(out / 'control_by_frame.csv', rows)
    summary = [dict(model=name, frames_0=rows[0][name],
                    occluded_mean=float(np.mean([row[name] for row in rows[1:]])))
               for name in MODELS]
    write_csv(out / 'control_summary.csv', summary)
    return ['control_settings.json', 'control_by_frame.csv', 'control_summary.csv',
            'cnn/weights.pt', 'cnn/completed.json', 'gfc_random_init/weights.pt', 'gfc_random_init/completed.json']


def snapshot_with_flag(raw, t, gap):
    start = max(0, t - probe.HISTORY)
    elapsed = np.arange(start, t)
    missing = np.zeros(len(elapsed), dtype=bool) if gap is None else (
        (elapsed >= gap[0]) & (elapsed < gap[1]))
    # The decision uses the newest arrived loss flag, without reading a future observation.
    return probe.features(raw[:, start:t], missing), bool(missing[-1])


@torch.inference_mode()
def rollback(job, out, config, device, model, gfc, source, test):
    archive = job.out / forward.NAME
    verified = controls.read(ROOT / 'work_dir' / f'{forward.NAME}_verified.json')['sha256']
    modules, hashes = [], {}
    for name, module in [('base_vsm', VisibleEvidence(model.num_point, model.num_class)),
                         ('final_vsm', MultiscaleEvidence(model.num_class))]:
        folder = archive / name
        receipt = controls.read(folder / 'completed.json')
        if receipt['settings']['source'] != source:
            raise ValueError('Final VSM has different source inputs')
        for file in ('weights.pt', 'completed.json'):
            path = folder / file
            controls.check_hash(path, verified[str(path.relative_to(ROOT))])
        weights = folder / 'weights.pt'
        controls.check_hash(weights, receipt['sha256'])
        hashes[name] = receipt['sha256']
        modules.append(controls.load_weights(module.to(device), weights))
    combined = forward.CombinedVSM(*modules).eval()
    return evaluate_rollback(out, config, device, model, gfc, source, test, combined, hashes)


@torch.inference_mode()
def evaluate_rollback(out, config, device, model, gfc, source, test, combined, hashes):
    eligible = np.flatnonzero(controls.lengths(test) >= probe.TIMES[-1])
    if not len(eligible):
        raise ValueError('No eligible stream clips')
    ids = np.sort(np.random.default_rng(2026).choice(eligible, min(1024, len(eligible)), replace=False))
    target = np.asarray(test.label)[ids]
    rows, all_predictions = [], []
    with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for gap in (None, *GAPS):
            for t in probe.TIMES:
                batches = []
                active = 0
                for start in range(0, len(ids), config['test_batch_size']):
                    take = ids[start:start + config['test_batch_size']]
                    samples, flags = zip(*(snapshot_with_flag(test.raw_sample(i), t, gap) for i in take))
                    batch = probe.batch_input(samples, device)
                    scores = probe.logits(model, (gfc, None, combined), *batch, forward.MODES)
                    if not torch.isfinite(scores).all():
                        raise ValueError('Nonfinite stream scores')
                    pred = scores.argmax(-1).cpu().numpy()
                    restored = np.where(flags, pred[:, 1], pred[:, 2])
                    active += sum(flags)
                    batches.append(np.column_stack((pred, restored)))
                pred = np.concatenate(batches)
                if len(pred) != len(ids) or (not active and not np.array_equal(pred[:, 2], pred[:, 3])):
                    raise ValueError('Invalid stream predictions')
                all_predictions.append(pred)
                hits = pred == target[:, None]
                name = 'clean' if gap is None else f'gap_{gap[0]}_{gap[1] - 1}'
                scores = {k: float(100 * hits[:, j].mean())
                          for j, k in enumerate(('interpolation', 'gfc', 'vsm', 'fallback'))}
                delta = scores['fallback'] - scores['vsm']
                rows.append(dict(condition=name, frames_arrived=t, samples=len(ids), fallback_active=active,
                                 **scores, fallback_vs_vsm_pp=delta,
                                 fixed=int((~hits[:, 2] & hits[:, 3]).sum()),
                                 broken=int((hits[:, 2] & ~hits[:, 3]).sum())))
                print(f'{name}, t={t}, VSM {scores["vsm"]:.3f}%, fallback {scores["fallback"]:.3f}%, '
                      f'change {delta:+.3f} pp', flush=True)
    write_csv(out / 'fallback_stream.csv', rows)
    np.savez_compressed(out / 'fallback_predictions.npz', indices=ids, labels=target,
                        results=np.stack(all_predictions),
                        modes=['interpolation', 'gfc', 'vsm', 'fallback'], times=probe.TIMES)
    json_write(out / 'fallback_settings.json', dict(
        source=source, weights=hashes, gaps=[list(gap) for gap in GAPS], fps=probe.FPS,
        clip_seed=2026, history=probe.HISTORY, rule='bypass VSM if latest arrived frame is marked missing'))
    return ['fallback_stream.csv', 'fallback_predictions.npz', 'fallback_settings.json']


def run(device, shutdown):
    complete = ROOT / 'work_dir' / f'{NAME}_verified.json'
    if complete.exists():
        for path, checksum in controls.read(complete)['sha256'].items():
            controls.check_hash(ROOT / path, checksum)
        print(f'Already verified: {complete}', flush=True)
        return
    if shutdown:
        check_shutdown_command(SHUTDOWN)
    torch.cuda.set_device(device)
    # Small, predeclared primary dataset for the architecture and window probes.
    job = next(experiments(device))
    config, cuda, model, gfc, source = forward.load_backbone(job)
    out = job.out / NAME
    out.mkdir(exist_ok=True)
    test, windows = checked_test(config, job.out / 'windows.npz', test_samples=job.split_sizes['test'])
    files = train_controls(job, out, config, cuda, model, gfc, source, test, windows)
    files += rollback(job, out, config, cuda, model, gfc, source, test)
    checksums = {str((out / name).relative_to(ROOT)): digest(out / name) for name in files}
    for path, checksum in checksums.items():
        controls.check_hash(ROOT / path, checksum)
    json_write(complete, dict(
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        sha256=checksums))
    print(f'Controls and fallback verified: {complete}', flush=True)
    if shutdown:
        os.sync()
        print('All requested results saved. Requesting AutoDL shutdown.', flush=True)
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
