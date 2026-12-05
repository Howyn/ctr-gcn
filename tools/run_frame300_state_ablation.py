"""Test temporal state controls on the fixed NTU60 baseline without training."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu_frame300 import FRAME_COUNTS, MASK_SEEDS, OccludedFrames, window_starts
from model.mamba_frame_state import (check_standard_scan, isolate_gap, prepare_scan, scan, token_mask,
                                     token_observation_fraction)
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import (DEFAULT_OUT, SHUTDOWN, json_write, load_completed_evaluation,
                                         load_evaluation, verify_report)
from tools.run_frame_occlusion import write_csv


COUNTS = (0, 30, 50)
MASK_SEED = MASK_SEEDS[0]
STATE_RULES = ('standard', 'write_only', 'freeze', 'duration')
VARIANTS = ('native', 'standard', 'mask_pool', *STATE_RULES[1:])
FACTORIAL_VARIANTS = ('native', 'standard', 'mask_pool', 'write_only', 'mask_pool_write_only')
OBSERVED_WRITE_RULES = ('observed_hard_write', 'observed_soft_write')
VISIBILITY_VARIANTS = ('native', 'standard', 'mask_pool', 'write_only',
                       'observed_pool', *OBSERVED_WRITE_RULES)
DELTA_RULES = ('observed_delta_only', 'observed_freeze_soft_write')
DELTA_PROBE_RULES = ('standard', *OBSERVED_WRITE_RULES, *DELTA_RULES)
EXPERIMENT_VARIANTS = {'state': VARIANTS, 'factorial': FACTORIAL_VARIANTS, 'visibility': VISIBILITY_VARIANTS,
                       'visibility_delta': (*VISIBILITY_VARIANTS, *DELTA_RULES)}
REPORT_NAMES = {'state': 'results_state_ablation', 'factorial': 'results_pool_write_factorial',
                'visibility': 'results_visibility_write', 'visibility_delta': 'results_visibility_delta'}
PROBE_START, PROBE_END, POST_GAP = 25, 33, 4
PROBE_BATCHES = 4
PROBE_FRAME_START, PROBE_FRAME_END = 4 * PROBE_START + 1, 4 * PROBE_END - 1


@contextmanager
def controlled_scan_precision():
    """Use full FP32 matmul without changing the baseline's AMP path."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_tf32
    matmul.allow_tf32 = False
    try:
        with torch.autocast('cuda', enabled=False):
            yield
    finally:
        matmul.allow_tf32 = previous


def masked_pool(tokens, missing, people):
    """Average the retained time positions before the original person average."""
    valid = ~missing
    count = valid.sum(dim=1, keepdim=True)
    pooled = tokens.masked_fill(missing[..., None], 0).sum(dim=1) / count.clamp_min(1)
    pooled = torch.where(count > 0, pooled, tokens.mean(dim=1))
    return pooled.unflatten(0, (-1, people)).mean(dim=1)


def post_gap_drift(mamba, normalized, clean_inputs, reference, active_people):
    """Replace scan inputs only inside a controlled gap on clean token sequences."""
    missing = torch.zeros(normalized.shape[:2], dtype=torch.bool, device=normalized.device)
    missing[:, PROBE_START:PROBE_END] = True
    damaged = prepare_scan(mamba, normalized.masked_fill(missing[..., None], 0))
    isolated = isolate_gap(clean_inputs, damaged, missing)
    after_gap = slice(PROBE_END, PROBE_END + POST_GAP)
    values = []
    for rule in STATE_RULES:
        changed = scan(mamba, isolated, missing, rule)
        rms = (changed[:, after_gap] - reference[:, after_gap]).square().mean(dim=-1).sqrt()
        values.append(rms[active_people].sum(dim=0))
    return torch.stack(values)


def scan_observed_writes(mamba, inputs, fraction, *, adjust_delta):
    missing = fraction == 0
    outputs = {
        'observed_hard_write': scan(mamba, inputs, missing, 'write_only'),
        'observed_soft_write': scan(mamba, inputs, None, 'standard', write_weight=fraction),
    }
    if adjust_delta:
        outputs['observed_delta_only'] = scan(mamba, inputs, None, 'standard', delta_weight=fraction)
        outputs['observed_freeze_soft_write'] = scan(mamba, inputs, missing, 'freeze', write_weight=fraction)
    return outputs


def observed_gap_drift(model, clean_inputs, gap_tokens, fraction, reference, active_people):
    """Hold scan inputs fixed outside the gap so drift measures persistence through the recurrence."""
    mamba = model.temporal_mamba
    inside = torch.zeros_like(fraction, dtype=torch.bool)
    inside[:, PROBE_START:PROBE_END] = True
    damaged = prepare_scan(mamba, model.temporal_norm(gap_tokens.float()))
    isolated = isolate_gap(clean_inputs, damaged, inside)
    outputs = {'standard': scan(mamba, isolated, None, 'standard')}
    outputs.update(scan_observed_writes(mamba, isolated, fraction.masked_fill(~inside, 1), adjust_delta=True))
    after_gap = slice(PROBE_END, PROBE_END + POST_GAP)
    values = [(outputs[rule][:, after_gap] - reference[:, after_gap]).square().mean(dim=-1).sqrt()
              for rule in DELTA_PROBE_RULES]
    return torch.stack([rms[active_people].sum(dim=0) for rms in values])


def evaluate_condition(model, dataset, config, device, *, experiment='state'):
    loader = torch.utils.data.DataLoader(dataset, batch_size=config['test_batch_size'], shuffle=False,
                                         num_workers=config['num_worker'], pin_memory=True)
    mamba = model.temporal_mamba
    predictions, recorded_indices = [], []
    finite = torch.ones((), dtype=torch.bool, device=device)
    marked_tokens = torch.zeros((), dtype=torch.long, device=device)
    fully_masked = torch.zeros((), dtype=torch.long, device=device)
    partial_tokens = torch.zeros((), dtype=torch.long, device=device)
    adjust_delta = experiment == 'visibility_delta'
    observed = experiment == 'visibility' or adjust_delta
    recovery_rules = DELTA_PROBE_RULES if adjust_delta else STATE_RULES
    recovery = torch.zeros((len(recovery_rules), POST_GAP), device=device)
    probe_people = torch.zeros((), dtype=torch.long, device=device)
    clean = dataset.count == 0
    variants = EXPERIMENT_VARIANTS[experiment]
    rules = STATE_RULES if experiment == 'state' else STATE_RULES[:2]
    if clean:
        rules = rules[:1]
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
        for batch_index, (data, _, indices, frames_missing) in enumerate(loader):
            data = data.to(device, non_blocking=True)
            tokens, people = model.temporal_tokens(data)
            missing = token_mask(frames_missing.to(device, non_blocking=True), tokens.shape[1], people)
            native = model.classify_tokens(tokens + mamba(model.temporal_norm(tokens)), people)
            probe_delta = adjust_delta and clean and batch_index < PROBE_BATCHES
            if probe_delta:
                gap_data = data.clone()
                # Positions, relative coordinates, and the motion steps incident to the gap.
                gap_data[:, :, PROBE_FRAME_START:PROBE_FRAME_END] = 0
                gap_data[:, 6:, PROBE_FRAME_START - 1] = 0
                gap_tokens, _ = model.temporal_tokens(gap_data)
                gap_fraction = token_observation_fraction(gap_data[:, :3], gap_tokens.shape[1])
            with controlled_scan_precision():
                normalized = model.temporal_norm(tokens.float())
                inputs = prepare_scan(mamba, normalized)
                scanned = {rule: scan(mamba, inputs, missing, rule) for rule in rules}
                if clean and batch_index == 0:
                    check_standard_scan(mamba, normalized, scanned['standard'])
                    print('  Standard scan matched upstream Mamba with TF32 matmul disabled.', flush=True)
                if clean and experiment == 'state' and batch_index < PROBE_BATCHES:
                    active = data[:, :3].ne(0).any(dim=(1, 2, 3)).reshape(-1)
                    recovery += post_gap_drift(mamba, normalized, inputs, scanned['standard'], active)
                    probe_people += active.sum()
                if probe_delta:
                    active = data[:, :3].ne(0).any(dim=(1, 2, 3)).reshape(-1)
                    recovery += observed_gap_drift(
                        model, inputs, gap_tokens, gap_fraction, scanned['standard'], active)
                    probe_people += active.sum()
                if observed:
                    fraction = token_observation_fraction(data[:, :3], tokens.shape[1])
                    observed_missing = fraction == 0
                    observed_outputs = scan_observed_writes(mamba, inputs, fraction, adjust_delta=adjust_delta)
                    partial_tokens += ((fraction > 0) & (fraction < 1)).sum()

            residual = tokens + scanned['standard']
            logits = {'native': native, 'standard': model.classify_tokens(residual, people)}
            if clean:
                logits.update({variant: logits['standard'] for variant in variants[2:]})
            else:
                logits['mask_pool'] = model.fc(model.drop_out(masked_pool(residual, missing, people)))
                logits.update({rule: model.classify_tokens(tokens + scanned[rule], people)
                               for rule in rules[1:]})
                if experiment == 'factorial':
                    pooled = masked_pool(tokens + scanned['write_only'], missing, people)
                    logits['mask_pool_write_only'] = model.fc(model.drop_out(pooled))
            if observed:
                pooled = masked_pool(residual, observed_missing, people)
                logits['observed_pool'] = model.fc(model.drop_out(pooled))
                logits.update({variant: model.classify_tokens(tokens + output, people)
                               for variant, output in observed_outputs.items()})
            scores = torch.stack([logits[variant] for variant in variants])
            finite &= torch.isfinite(scores).all()
            predictions.append(scores.argmax(dim=-1).cpu().numpy())
            recorded_indices.append(indices.numpy())
            sample_mask = missing.unflatten(0, (-1, people))[:, 0]
            marked_tokens += sample_mask.sum()
            fully_masked += sample_mask.all(dim=1).sum()
            if (batch_index + 1) % max(1, len(loader) // 4) == 0:
                print(f'  Processed {batch_index + 1}/{len(loader)} batches.', flush=True)

    if not finite.item() or not predictions:
        raise RuntimeError(f'No finite predictions for the {dataset.count}-frame condition.')
    np.testing.assert_array_equal(np.concatenate(recorded_indices), np.arange(len(dataset)))
    coverage = dict(mean_masked_tokens=marked_tokens.item() / len(dataset),
                    samples_with_every_token_masked=fully_masked.item())
    if observed:
        coverage['mean_partial_person_tokens_per_clip'] = partial_tokens.item() / len(dataset)
    return np.concatenate(predictions, axis=1), coverage, recovery.cpu().numpy(), probe_people.item()


def factorial_effects(count, hits):
    _, standard, pool, write, combined = 100 * hits.mean(axis=1)
    return dict(frames=count, standard_top1=standard, mask_pool_top1=pool, write_only_top1=write,
                combined_top1=combined, combined_vs_pool_pp=combined - pool,
                combined_vs_write_pp=combined - write, interaction_pp=(combined - pool) - (write - standard))


def visibility_effects(count, hits):
    _, standard, mask_pool, known_write, observed_pool, hard, soft = 100 * hits.mean(axis=1)
    hard_correct, soft_correct = hits[-2:]
    return dict(frames=count, standard_top1=standard, supplied_mask_pool_top1=mask_pool,
                supplied_mask_write_top1=known_write, observed_pool_top1=observed_pool,
                observed_hard_write_top1=hard, observed_soft_write_top1=soft,
                soft_vs_hard_pp=soft - hard, soft_vs_observed_pool_pp=soft - observed_pool,
                soft_fixes_hard=int((soft_correct & ~hard_correct).sum()),
                soft_breaks_hard=int((~soft_correct & hard_correct).sum()))


def run(args):
    experiment = args.experiment
    adjust_delta = experiment == 'visibility_delta'
    seed = args.mask_seed
    counts = FRAME_COUNTS if experiment == 'factorial' else COUNTS
    variants = EXPERIMENT_VARIANTS[experiment]
    config, receipt, _, checkpoint = load_completed_evaluation(args)
    source_report = args.out / 'results_all_copies'
    source = verify_report(source_report, receipt)
    if source['mask_policy'] != 'all_copies' or not set(counts).issubset(source['frame_counts']):
        raise ValueError(f'Expected an all-copies report with frame counts {counts} in {source_report}')
    model, feeder, device = load_evaluation(config, checkpoint)
    with np.load(source_report / 'windows.npz', allow_pickle=False) as windows:
        np.testing.assert_array_equal(windows['samples'], feeder.sample_name)
        if seed == MASK_SEED:
            starts = {count: windows[f'frames_{count}_seed_{seed}'] for count in counts}
        else:
            starts = {count: window_starts(len(feeder), count, seed) for count in counts}

    rows, prediction_arrays, coverage_rows, drift_rows = [], {}, [], []
    calibration, effects = [], []
    for count in counts:
        print(f'Evaluating {count} frames (mask seed {seed}) on {len(feeder)} test samples.', flush=True)
        dataset = OccludedFrames(feeder, starts[count], count, mask_all_copies=True, include_missing=True)
        prediction, coverage, recovery, people = evaluate_condition(
            model, dataset, config, device, experiment=experiment)
        prediction_arrays[f'frames_{count}'] = prediction
        coverage_rows.append(dict(frames=count, **coverage))
        hits = prediction == feeder.label[None, :]
        standard = hits[variants.index('standard')]
        for variant, correct in zip(variants, hits):
            rows.append(dict(frames=count, variant=variant, top1=100 * correct.mean(),
                             delta_vs_standard_pp=100 * (correct.mean() - standard.mean()),
                             corrected=int((correct & ~standard).sum()), lost=int((~correct & standard).sum())))
            print(f'  {variant}: {rows[-1]["top1"]:.3f}%', flush=True)
        if seed == MASK_SEED or count == 0:
            saved_native = source['scores'][f'frames_{count}']
            reproduced_native = 100 * hits[0].mean()
            calibration.append(dict(frames=count, saved_top1=saved_native, reproduced_top1=reproduced_native))
            print(f'  Native minus saved baseline: {reproduced_native - saved_native:+.3f} pp.', flush=True)
        if experiment == 'factorial':
            effects.append(factorial_effects(count, hits))
        elif experiment == 'visibility':
            effects.append(visibility_effects(count, hits))
        elif adjust_delta:
            visibility_hits = hits[:len(VISIBILITY_VARIANTS)]
            effect = visibility_effects(count, visibility_hits)
            delta, freeze = 100 * hits[-2:].mean(axis=1)
            soft = effect['observed_soft_write_top1']
            effect.update(observed_delta_only_top1=delta, observed_freeze_soft_write_top1=freeze,
                          delta_vs_soft_pp=delta - soft, freeze_soft_vs_soft_pp=freeze - soft)
            effects.append(effect)
        if count == 0 and (experiment == 'state' or adjust_delta):
            if not people or not np.isfinite(recovery).all():
                raise RuntimeError('The controlled token-gap probe produced no finite observations.')
            probe_rules = DELTA_PROBE_RULES if adjust_delta else STATE_RULES
            for rule, offsets in zip(probe_rules, recovery / people):
                for offset, rms in enumerate(offsets, 1):
                    drift_rows.append(dict(variant=rule, offset_after_gap=offset, active_people=people,
                                           mean_rms_to_clean=float(rms)))

    with tempfile.TemporaryDirectory(dir=args.report.parent, prefix='.state-ablation-') as temp:
        temp = Path(temp)
        write_csv(temp / 'top1.csv', rows)
        write_csv(temp / 'mask_coverage.csv', coverage_rows)
        analysis_files = []
        if effects:
            effects_file = {'factorial': 'factorial.csv', 'visibility': 'visibility_write.csv',
                            'visibility_delta': 'visibility_delta.csv'}[experiment]
            write_csv(temp / effects_file, effects)
            analysis_files.append(effects_file)
        if drift_rows:
            write_csv(temp / 'post_gap_drift.csv', drift_rows)
            analysis_files.append('post_gap_drift.csv')
        np.savez_compressed(temp / 'predictions.npz', samples=feeder.sample_name, labels=feeder.label,
                            variants=variants, **prediction_arrays)
        np.savez_compressed(temp / 'windows.npz', samples=feeder.sample_name,
                            **{f'frames_{count}_seed_{seed}': values for count, values in starts.items()})
        files = ('top1.csv', 'mask_coverage.csv', *analysis_files, 'predictions.npz', 'windows.npz')
        details = {}
        if experiment == 'state' or adjust_delta:
            details.update(probe_interval=[PROBE_START, PROBE_END], probe_batches=PROBE_BATCHES)
        if adjust_delta:
            details['probe_frame_interval'] = [PROBE_FRAME_START, PROBE_FRAME_END]
        if experiment == 'visibility' or adjust_delta:
            details.update(visibility_input='observed_xyz', frames_per_visibility_bin=4,
                           absent_slot_policy='preserve_if_another_actor_is_visible')
        json_write(temp / 'metadata.json', dict(checkpoint=str(checkpoint),
                   checkpoint_sha256=receipt['checkpoint_sha256'], data_sha256=receipt['data_sha256'],
                   launch_config_sha256=receipt['launch_config_sha256'], native_calibration=calibration,
                   experiment=experiment, scan_precision='fp32_no_tf32_matmul',
                   torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                   source_windows_sha256=source['artifacts']['windows.npz'], frames=counts, mask_seed=seed,
                   mask_policy='all_copies', artifacts={name: digest(temp / name) for name in files}, **details))
        temp.rename(args.report)
    print(f'Saved verified input provenance and results in {args.report}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', dest='out', type=Path, default=DEFAULT_OUT.with_name(DEFAULT_OUT.name + '_clean18'))
    parser.add_argument('--report', type=Path, help='New output directory for the ablation results')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--mask-seed', type=int, choices=MASK_SEEDS, default=MASK_SEED,
                        help='Use a fresh mask seed for the visibility-write replication')
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument('--pool-write-factorial', dest='experiment', action='store_const', const='factorial',
                            help='Compare masked pooling and write suppression separately and together at all frame counts')
    experiment.add_argument('--visibility-write', dest='experiment', action='store_const', const='visibility',
                            help='Compare hard and soft write controls estimated from the observed XYZ')
    experiment.add_argument('--visibility-delta', dest='experiment', action='store_const', const='visibility_delta',
                            help='Compare observed write, step-size, and freeze controls with a gap recovery probe')
    parser.set_defaults(experiment='state')
    parser.add_argument('--shutdown', action='store_true', help='Request AutoDL shutdown after saving all results')
    args = parser.parse_args()
    if args.device < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Device must be nonnegative and batch size must be positive.')
    if args.mask_seed != MASK_SEED and args.experiment not in ('visibility', 'visibility_delta'):
        parser.error('New mask seeds require --visibility-write or --visibility-delta.')
    args.out = args.out.resolve(strict=True)
    args.data = args.data.resolve(strict=True)
    report_name = REPORT_NAMES[args.experiment]
    if args.mask_seed != MASK_SEED:
        report_name = f'{report_name}_seed{args.mask_seed}'
    args.report = (args.report or args.out / report_name).resolve()
    if args.report.exists():
        parser.error(f'Output already exists: {args.report}. Use --report for another evaluation.')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.shutdown:
        check_shutdown_command(SHUTDOWN)
    run(args)
    if args.shutdown:
        os.sync()
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


if __name__ == '__main__':
    main()
