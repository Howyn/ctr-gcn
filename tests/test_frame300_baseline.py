import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import DEFAULT, patch

import numpy as np
import torch

from feeders.feeder_ntu_frame300 import (FRAME_COUNTS, Feeder, InterpolatedFrames, OccludedFrames,
                                        frame_features, window_starts)
from model.mamba_frame_state import ScanInputs
from model.ctrgcn_mamba_segment import Model as SegmentModel, SegmentReadout, VisibleLocalMotion
from tools import run_frame300_baseline as baseline
from tools import run_frame300_readout_replication as replication
from tools import run_frame300_state_ablation as ablation
from tools.watch_frame300_readout import verified_readout_results


def skeleton():
    raw = np.zeros((3, 30, 25, 2), dtype=np.float32)
    values = np.arange(12, dtype=np.float32)[:, None] + np.arange(25, dtype=np.float32)[None, :] - 1
    raw[:, :12, :, 0] = values
    return raw


class Frame300FeatureTests(unittest.TestCase):
    def test_interpolation_uses_visible_endpoints_and_keeps_original_observation_mask(self):
        raw = np.zeros((3, 80, 25, 2), dtype=np.float32)
        raw[..., 0] = np.arange(1, 81, dtype=np.float32)[None, :, None]
        clean = frame_features(raw)
        raw[:, 20:30, :, 0] = 1234  # The masked coordinates must not affect imputation.

        class FeederStub:
            label = [1]

            def raw_sample(self, index):
                return raw

        filled, _, _, observed = InterpolatedFrames(FeederStub(), [20], 10, include_observed=True)[0]
        synthetic = np.isin(np.arange(300) % 80, np.arange(20, 30))
        np.testing.assert_allclose(filled, clean, atol=1e-5)
        np.testing.assert_array_equal(observed[0], ~synthetic)
        np.testing.assert_array_equal(observed[1], False)
        edge, *_ = InterpolatedFrames(FeederStub(), [0], 10)[0]
        np.testing.assert_array_equal(edge[:, np.arange(300) % 80 < 10], 0)

    def test_repetition_relative_coordinates_and_absent_actor(self):
        raw = skeleton()
        features = frame_features(raw)
        self.assertEqual(features.shape, (9, 300, 25, 2))
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_array_equal(features[:3, 12:24], raw[:, :12])
        np.testing.assert_array_equal(features[3:6, :, 1], 0)
        np.testing.assert_array_equal(features[3:6, 0, 2, 0], 1)
        np.testing.assert_array_equal(features[6:, 0, :, 0], 1)
        np.testing.assert_array_equal(features[6:, -1], 0)
        np.testing.assert_array_equal(features[..., 1], 0)

    def test_occlusion_preserves_positions_and_zeros_motion_on_both_boundaries(self):
        raw = skeleton()
        original = raw.copy()
        unmasked = frame_features(raw)
        masked = frame_features(raw, start=5, count=50)
        np.testing.assert_array_equal(masked[:, 5:55], 0)
        np.testing.assert_array_equal(masked[6:, 4], 0)
        np.testing.assert_array_equal(masked[:6, :5], unmasked[:6, :5])
        np.testing.assert_array_equal(masked[:, 55:], unmasked[:, 55:])
        np.testing.assert_array_equal(raw, original)

    def test_naturally_missing_person_frame_invalidates_adjacent_motion(self):
        raw = skeleton()
        raw[:, 3:10, :, 1] = raw[:, 3:10, :, 0]
        features = frame_features(raw)
        np.testing.assert_array_equal(features[:, :3, :, 1], 0)
        np.testing.assert_array_equal(features[6:, 9, :, 1], 0)
        np.testing.assert_array_equal(features[6:, 3, :, 1], 1)

    def test_audit_masks_every_copy_with_a_window_crossing_the_repeat_boundary(self):
        raw = skeleton()
        observed = frame_features(raw, 8, 10, mask_all_copies=True)
        visible = np.isin(np.arange(300) % 12, [6, 7])
        original = frame_features(raw)
        np.testing.assert_array_equal(observed[:, ~visible], 0)
        np.testing.assert_array_equal(observed[:6, visible], original[:6, visible])
        np.testing.assert_array_equal(observed[6:, 7::12], 0)
        np.testing.assert_array_equal(observed[6:, 6::12], original[6:, 6::12])

    def test_all_window_lengths_are_reproducible_and_fit_in_first_100_frames(self):
        for count in FRAME_COUNTS:
            starts = window_starts(100, count, 2026)
            np.testing.assert_array_equal(starts, window_starts(100, count, 2026))
            self.assertTrue(((starts >= 0) & (starts + count <= 100)).all())
        np.testing.assert_array_equal(window_starts(100, 0, 2026), 0)

    def test_training_and_clean_evaluation_share_features_and_use_separate_splits(self):
        xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'ntu.npz'
            np.savez(archive, x_train=xyz, y_train=[[0, 1]], x_test=xyz, y_test=[[1, 0]])
            train = Feeder(archive, split='train')
            test = Feeder(archive, split='test')
            clean = OccludedFrames(test, window_starts(1, 0, 2026), 0)
            np.testing.assert_array_equal(train[0][0], clean[0][0])
            self.assertEqual((train[0][1], clean[0][1]), (1, 0))
            audit = OccludedFrames(test, [8], 10, mask_all_copies=True)
            np.testing.assert_array_equal(audit[0][0], frame_features(skeleton(), 8, 10, mask_all_copies=True))
            with_mask = OccludedFrames(test, [8], 10, mask_all_copies=True, include_missing=True)
            features, label, index, missing = with_mask[0]
            np.testing.assert_array_equal(features, audit[0][0])
            self.assertEqual((label, index), audit[0][1:])
            np.testing.assert_array_equal(missing, ~np.isin(np.arange(300) % 12, [6, 7]))
            clean_with_mask = OccludedFrames(test, [0], 0, include_missing=True)
            self.assertFalse(clean_with_mask[0][3].any())

    def test_rotation_only_changes_training_xyz_before_deriving_the_other_channels(self):
        xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'ntu.npz'
            np.savez(archive, x_train=xyz, y_train=[[1]], x_test=xyz, y_test=[[1]])
            clean = Feeder(archive, split='test')[0][0]
            augmented = Feeder(archive, split='train', rotation_radians=0.2)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2)
                rotated = augmented[0][0]
            self.assertFalse(np.allclose(rotated[:3], clean[:3]))
            np.testing.assert_allclose(np.linalg.norm(rotated[:3], axis=0), np.linalg.norm(clean[:3], axis=0),
                                       rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(rotated[3:6], rotated[:3] - rotated[:3, :, 1:2])
            np.testing.assert_array_equal(rotated[6:, :-1], rotated[:3, 1:] - rotated[:3, :-1])
            np.testing.assert_array_equal(rotated[..., 1], 0)
            np.testing.assert_array_equal(clean, frame_features(skeleton()))
            with self.assertRaisesRegex(ValueError, 'only available for training'):
                Feeder(archive, split='test', rotation_radians=0.2)


class SegmentReadoutTests(unittest.TestCase):
    def test_replication_reuses_windows_and_averages_only_new_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            archive = folder / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            args = SimpleNamespace(out=folder / 'results', data=archive, device=0)
            saved = []
            for name in replication.RUNS:
                config = dict(model='model.ctrgcn_mamba_segment.Model', work_dir=name, seed=1, model_args={
                    'use_reliability': name == 'reliable-readout', 'use_local_motion': False})
                metadata = dict(scores={'model': name, 'frames_40': 90., 'frames_50': 80.},
                                mask_policy='all_copies', mask_seeds=[2026], source_windows_sha256='windows')
                saved.append((config, {'epoch': 18}, metadata, f'{name}.pt'))
            with patch.object(replication, 'load_completed_evaluation', side_effect=saved), \
                    patch.object(replication, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(replication, 'evaluate_top1', side_effect=[40., 42., 25., 27., 41., 43., 28., 29.]) as score:
                replication.run(args)
            self.assertEqual(score.call_count, 8)
            for plain, reliable in zip(score.call_args_list[:4], score.call_args_list[4:]):
                first, second = plain.args[1], reliable.args[1]
                self.assertTrue(first.mask_all_copies and second.mask_all_copies)
                self.assertEqual(first.count, second.count)
                np.testing.assert_array_equal(first.starts, second.starts)
            rows = (args.out / 'mean_new_seeds.csv').read_text(encoding='utf-8')
            self.assertIn('40,41.0,42.0,1.0', rows)
            self.assertIn('50,26.0,28.5,2.5', rows)

    def test_full_candidate_preserves_initial_clean_readout_and_connects_both_layers(self):
        fake_mamba = ModuleType('mamba_ssm')
        fake_mamba.Mamba = lambda **_: torch.nn.Identity()
        with patch.dict(sys.modules, {'mamba_ssm': fake_mamba}):
            model = SegmentModel(use_local_motion=True, num_point=25, num_person=2, in_channels=9,
                                 graph='graph.ntu_rgb_d.Graph', graph_args={'labeling_mode': 'spatial'})
        data = torch.ones(1, 9, 40, 25, 2)
        tokens = torch.randn(2, 10, model.fc.in_features)
        expected = model.classify_tokens(tokens + model.temporal_norm(tokens), 2)
        with patch.object(model, 'temporal_tokens', return_value=(tokens, 2)):
            output = model(data)
        torch.testing.assert_close(output, expected)
        output.square().mean().backward()
        self.assertTrue(model.segment_readout.score[-1].weight.grad.ne(0).any())
        self.assertTrue(model.local_motion.project.weight.grad.ne(0).any())

    def test_filled_input_can_use_original_actor_observations(self):
        fake_mamba = ModuleType('mamba_ssm')
        fake_mamba.Mamba = lambda **_: torch.nn.Identity()
        with patch.dict(sys.modules, {'mamba_ssm': fake_mamba}):
            model = SegmentModel(num_point=25, num_person=2, in_channels=9,
                                 graph='graph.ntu_rgb_d.Graph', graph_args={'labeling_mode': 'spatial'})
        data = torch.ones(1, 9, 8, 25, 2)
        tokens = torch.randn(2, 2, model.fc.in_features)
        observed = torch.tensor([[[True, True, False, False, True, True, True, True], [False] * 8]])
        with patch.object(model, 'temporal_tokens', return_value=(tokens, 2)), \
                patch.object(model.segment_readout, 'forward', wraps=model.segment_readout.forward) as readout:
            model(data, observed=observed)
            torch.testing.assert_close(readout.call_args.args[1], torch.tensor([[0.5, 1.0], [0.0, 0.0]]))

    def test_initial_readout_is_uniform_on_clean_tokens_and_ignores_hidden_features(self):
        readout = SegmentReadout(1, segment_length=2)
        tokens = torch.tensor([[[2.], [100.], [6.], [200.], [9.]]], requires_grad=True)
        torch.testing.assert_close(readout(tokens, torch.ones(1, 5)), tokens.mean(dim=1))
        torch.testing.assert_close(readout(tokens, torch.zeros(1, 5)), tokens.mean(dim=1))
        output = readout(tokens, torch.tensor([[1., 0., 0.25, 0., 0.]]))
        torch.testing.assert_close(output, torch.tensor([[2.8]]))
        output.sum().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertTrue(torch.isfinite(readout.score[-1].weight.grad).all())

    def test_local_motion_uses_only_adjacent_visible_tokens(self):
        local = VisibleLocalMotion(1)
        with torch.no_grad():
            local.project.weight.fill_(1)
        tokens = torch.tensor([[[0.], [100.], [1.], [3.]]], requires_grad=True)
        refined = local(tokens, torch.tensor([[1., 0., 1., 1.]]))
        torch.testing.assert_close(refined, torch.tensor([[[0.], [0.], [2.], [2.]]]))
        refined.sum().backward()
        self.assertEqual(tokens.grad[0, 1, 0].item(), 0)
        self.assertTrue(torch.isfinite(local.project.weight.grad).all())


class Frame300AblationTests(unittest.TestCase):
    def test_reuses_saved_windows_and_writes_paired_predictions(self):
        self.check_report('state', [[0, 1]] * 3 + [[0, 0], [1, 0], [1, 1]],
                          'top1.csv', '50,write_only,100.0,50.0,1,0')

    def test_factorial_reports_all_saved_frame_counts_and_combined_effect(self):
        self.check_report('factorial', [[0, 1]] * 4 + [[0, 0]], 'factorial.csv',
                          '50,50.0,50.0,50.0,100.0,50.0,50.0,50.0')

    def test_visibility_reports_paired_score_differences(self):
        self.check_report('visibility', [[0, 1]] * 4 + [[0, 0], [0, 1], [0, 0]], 'visibility_write.csv',
                          '50,50.0,50.0,50.0,100.0,50.0,100.0,50.0,0.0,1,0')

    def test_visibility_replication_saves_the_fresh_windows_and_calibrates_only_clean(self):
        self.check_report('visibility', [[0, 1]] * 4 + [[0, 0], [0, 1], [0, 0]], 'visibility_write.csv',
                          '50,50.0,50.0,50.0,100.0,50.0,100.0,50.0,0.0,1,0', seed=2027)

    def test_visibility_delta_reports_classification_and_gap_probe(self):
        self.check_report('visibility_delta', [[0, 1]] * 6 + [[0, 0], [0, 1], [0, 0]], 'visibility_delta.csv',
                          '50,50.0,50.0,50.0,50.0,50.0,100.0,50.0,50.0,1,0,50.0,100.0,-50.0,0.0')

    def check_report(self, experiment, predictions, report_name, expected_row, *, seed=2026):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            source = out / 'results_all_copies'
            source.mkdir()
            archive = out / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=np.repeat(xyz, 2, axis=0), y_test=[[1], [1]])
            feeder = Feeder(archive, split='test')
            counts = FRAME_COUNTS if experiment == 'factorial' else ablation.COUNTS
            starts = {f'frames_{count}_seed_2026': [count // 10, count // 5] for count in counts}
            np.savez(source / 'windows.npz', samples=feeder.sample_name, **starts)
            args = SimpleNamespace(out=out, report=out / 'report', experiment=experiment, mask_seed=seed)
            receipt = dict(checkpoint_sha256='checkpoint', data_sha256='data', launch_config_sha256='config')
            metadata = dict(mask_policy='all_copies', frame_counts=counts,
                            artifacts={'windows.npz': baseline.digest(source / 'windows.npz')},
                            scores={f'frames_{count}': 50.0 for count in counts})
            predictions = np.array(predictions)
            probe_rules = ablation.DELTA_PROBE_RULES if experiment == 'visibility_delta' else ablation.STATE_RULES
            recovery = np.zeros((len(probe_rules), ablation.POST_GAP))
            with patch.object(ablation, 'load_completed_evaluation', return_value=({}, receipt, {}, 'runs.pt')), \
                    patch.object(ablation, 'verify_report', return_value=metadata), \
                    patch.object(ablation, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(ablation, 'evaluate_condition', return_value=(predictions, {}, recovery, 2)) as score, \
                    patch.object(torch.cuda, 'get_device_name', return_value='test GPU'):
                ablation.run(args)
            self.assertEqual(score.call_count, len(counts))
            with np.load(args.report / 'windows.npz') as evaluated:
                for count, call in zip(counts, score.call_args_list):
                    dataset = call.args[1]
                    self.assertTrue(dataset.mask_all_copies and dataset.include_missing)
                    expected = starts[f'frames_{count}_seed_2026'] if seed == 2026 else window_starts(2, count, seed)
                    np.testing.assert_array_equal(dataset.starts, expected)
                    np.testing.assert_array_equal(evaluated[f'frames_{count}_seed_{seed}'], expected)
            with np.load(args.report / 'predictions.npz') as saved:
                np.testing.assert_array_equal(saved['frames_50'], predictions)
            self.assertIn(expected_row, (args.report / report_name).read_text(encoding='utf-8'))
            report_metadata = json.loads((args.report / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(report_metadata['mask_seed'], seed)
            calibration_counts = [item['frames'] for item in report_metadata['native_calibration']]
            self.assertEqual(calibration_counts, list(counts) if seed == 2026 else [0])
            if experiment == 'visibility_delta':
                rows = (args.report / 'post_gap_drift.csv').read_text(encoding='utf-8')
                self.assertIn('observed_freeze_soft_write,4,2,0.0', rows)

    def test_observed_gap_probe_keeps_scan_inputs_fixed_after_the_partial_boundary(self):
        length = ablation.PROBE_END + ablation.POST_GAP
        values = torch.ones(1, 1, length)
        clean = ScanInputs(*(values for _ in range(5)))
        damaged = ScanInputs(*(2 * values for _ in range(5)))
        fraction = torch.full((1, length), 0.25)
        model = SimpleNamespace(temporal_mamba=None, temporal_norm=torch.nn.Identity())
        with patch.object(ablation, 'prepare_scan', return_value=damaged), \
                patch.object(ablation, 'scan', return_value=values.transpose(1, 2)) as scan:
            ablation.observed_gap_drift(model, clean, values.transpose(1, 2), fraction,
                                       values.transpose(1, 2), torch.tensor([True]))
        _, isolated, _, _ = scan.call_args_list[0].args
        torch.testing.assert_close(isolated.current[..., ablation.PROBE_END:], values[..., ablation.PROBE_END:])
        scaled = scan.call_args_list[3].kwargs['delta_weight']
        self.assertEqual(scaled[0, ablation.PROBE_START].item(), 0.25)
        self.assertTrue((scaled[:, ablation.PROBE_END:] == 1).all())

    def test_combination_pools_the_write_suppressed_residual(self):
        class SyntheticGap(list):
            count = 50

        def classify(features):
            return torch.cat((torch.zeros_like(features), features), dim=-1)

        masks = torch.tensor([False] * 4 + [True] * 4)
        dataset = SyntheticGap([(torch.zeros(3, 8, 1, 1), 1, 0, masks)])
        model = SimpleNamespace(temporal_tokens=lambda _: (torch.zeros(1, 2, 1), 1),
                                temporal_mamba=torch.nn.Identity(), temporal_norm=torch.nn.Identity(),
                                classify_tokens=lambda tokens, _: classify(tokens.mean(dim=1)),
                                fc=classify, drop_out=torch.nn.Identity())
        outputs = {'standard': torch.tensor([[[-1.], [-4.]]]), 'write_only': torch.tensor([[[1.], [-4.]]])}
        config = dict(test_batch_size=1, num_worker=0, amp=False)
        with patch.object(ablation, 'prepare_scan'), \
                patch.object(ablation, 'scan', side_effect=lambda _, inputs, missing, rule: outputs[rule]):
            prediction, coverage, _, _ = ablation.evaluate_condition(
                model, dataset, config, torch.device('cpu'), experiment='factorial')
        np.testing.assert_array_equal(prediction[:, 0], [0, 0, 0, 0, 1])
        self.assertEqual(coverage['mean_masked_tokens'], 1)

    def test_visibility_runs_from_observed_xyz_even_for_zero_frame_condition(self):
        class SyntheticGap(list):
            count = 0

        xyz = torch.zeros(3, 8, 1, 1)
        xyz[:, 0] = 1
        dataset = SyntheticGap([(xyz, 0, 0, torch.zeros(8, dtype=torch.bool))])
        model = SimpleNamespace(temporal_tokens=lambda _: (torch.zeros(1, 2, 1), 1),
                                temporal_mamba=torch.nn.Identity(), temporal_norm=torch.nn.Identity(),
                                classify_tokens=lambda tokens, _: tokens.mean(dim=1),
                                fc=torch.nn.Identity(), drop_out=torch.nn.Identity())
        config = dict(test_batch_size=1, num_worker=0, amp=False)
        with patch.object(ablation, 'prepare_scan'), patch.object(ablation, 'check_standard_scan'), \
                patch.object(ablation, 'scan', return_value=torch.ones(1, 2, 1)) as scan:
            _, coverage, _, _ = ablation.evaluate_condition(
                model, dataset, config, torch.device('cpu'), experiment='visibility')
        self.assertEqual(scan.call_count, 3)
        torch.testing.assert_close(scan.call_args_list[1].args[2], torch.tensor([[False, True]]))
        torch.testing.assert_close(scan.call_args_list[2].kwargs['write_weight'], torch.tensor([[0.25, 0.0]]))
        self.assertEqual(coverage['mean_partial_person_tokens_per_clip'], 1)


class Frame300ShutdownTests(unittest.TestCase):
    def test_readout_watcher_requires_completed_matching_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            train, report = out / 'train', out / 'results'
            train.mkdir()
            report.mkdir()
            checkpoint = train / 'runs-18-22536.pt'
            checkpoint.write_bytes(b'checkpoint')
            receipt = dict(epoch=18, checkpoint=str(checkpoint), checkpoint_sha256=baseline.digest(checkpoint))
            baseline.json_write(train / 'completed.json', receipt)
            files = ('per_mask.csv', 'summary.csv', 'windows.npz')
            for name in files:
                (report / name).write_text(name, encoding='utf-8')
            artifacts = {name: baseline.digest(report / name) for name in files}
            result = dict(receipt, artifacts=artifacts, scores={'model': 'reliable-readout-local'},
                          mask_policy='all_copies', frame_counts=[0, 10, 20, 30, 40, 50],
                          source_windows_sha256='reference')
            baseline.json_write(report / 'baseline.json', result)
            self.assertEqual(verified_readout_results(out), report / 'summary.csv')
            checkpoint.write_bytes(b'wrong checkpoint')
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                verified_readout_results(out)
            (report / 'summary.csv').unlink()
            with self.assertRaises(FileNotFoundError):
                verified_readout_results(out)

    def test_verification_rejects_a_changed_evaluation_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory)
            receipt = {'checkpoint_sha256': 'test-checkpoint'}
            files = ('per_mask.csv', 'summary.csv', 'windows.npz')
            for name in files:
                (report / name).write_text(name, encoding='utf-8')
            artifacts = {name: baseline.digest(report / name) for name in files}
            baseline.json_write(report / 'baseline.json', dict(receipt, artifacts=artifacts))
            baseline.verify_report(report, receipt)
            (report / 'summary.csv').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'summary.csv'):
                baseline.verify_report(report, receipt)

    def test_shutdown_runs_only_after_training_and_report_verification(self):
        for failing_stage in ('train', 'evaluate', 'verify_report', None):
            with self.subTest(failing_stage=failing_stage), tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(data=Path('data.npz'), out=Path(directory), shutdown=True, preset='clean-12',
                                       audit_frame_copies=False, evaluate_all_copies=False)
                with patch.multiple(baseline, **{name: DEFAULT for name in (
                        'read_config', 'check_shutdown_command', 'check_archive', 'digest', 'train',
                        'evaluate', 'verify_report', 'request_shutdown')}) as stages, \
                        patch.object(subprocess, 'check_output', return_value='test-commit'), \
                        patch.object(baseline.os, 'sync', create=True):
                    if failing_stage is None:
                        baseline.run(args)
                        stages['train'].assert_called_once()
                        self.assertEqual(stages['train'].call_args.kwargs['preset'], 'clean-12')
                        self.assertEqual(stages['evaluate'].call_args.kwargs['preset'], 'clean-12')
                        stages['verify_report'].assert_called_once()
                        stages['request_shutdown'].assert_called_once_with(baseline.SHUTDOWN)
                    else:
                        stages[failing_stage].side_effect = RuntimeError(failing_stage)
                        with self.assertRaisesRegex(RuntimeError, failing_stage):
                            baseline.run(args)
                        stages['request_shutdown'].assert_not_called()

    def test_audit_does_not_enter_the_training_workflow(self):
        args = SimpleNamespace(audit_frame_copies='50', shutdown=False)
        with patch.object(baseline, 'audit_frame_copies') as audit, patch.object(baseline, 'train') as train:
            baseline.run(args)
        audit.assert_called_once_with(args)
        train.assert_not_called()

    def test_all_counts_audit_reuses_saved_windows_and_reports_both_means(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            train, report = out / 'train', out / 'results'
            train.mkdir()
            report.mkdir()
            archive = out / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            launch, checkpoint = train / 'launch.yaml', train / 'runs-7-8764.pt'
            launch.write_text('test_feeder_args: {split: test}\n', encoding='utf-8')
            checkpoint.write_bytes(b'test checkpoint')
            receipt = dict(checkpoint=str(checkpoint), checkpoint_sha256=baseline.digest(checkpoint),
                           data_sha256=baseline.digest(archive), launch_config_sha256=baseline.digest(launch))
            baseline.json_write(train / 'completed.json', receipt)
            counts = FRAME_COUNTS[1:]
            baseline.write_csv(report / 'per_mask.csv', [dict(frames=n, mask_seed=2026, top1=90 - n / 10)
                                                        for n in counts])
            (report / 'summary.csv').write_text('frames_0\n82\n', encoding='utf-8')
            np.savez(report / 'windows.npz', samples=feeder.sample_name,
                     **{f'frames_{n}_seed_2026': [n // 10] for n in counts})
            artifacts = {name: baseline.digest(report / name) for name in ('per_mask.csv', 'summary.csv', 'windows.npz')}
            baseline.json_write(report / 'baseline.json', dict(receipt, artifacts=artifacts, scores={'frames_0': 82}))
            args = SimpleNamespace(out=out, data=archive, device=0, batch_size=None, audit_frame_copies='all')
            with patch.object(baseline, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(baseline, 'evaluate_top1', side_effect=[100 - n for n in counts]) as score:
                baseline.audit_frame_copies(args)
            datasets = [call.args[1] for call in score.call_args_list]
            self.assertEqual([item.count for item in datasets], list(counts))
            self.assertEqual([item.starts[0] for item in datasets], [n // 10 for n in counts])
            self.assertTrue(all(item.mask_all_copies for item in datasets))
            result = json.loads((out / 'audit_frame_copies_all.json').read_text(encoding='utf-8'))
            self.assertEqual(result['clean_top1'], 82)
            self.assertEqual(result['window_only_occluded_mean'], 87)
            self.assertEqual(result['all_copies_occluded_mean'], 70)


class Frame300BudgetTests(unittest.TestCase):
    def test_ctrgcn24_trains_the_plain_model_and_reuses_exact_reference_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            reference, out = root / 'mamba', root / 'ctrgcn'
            reference.mkdir()
            out.mkdir()
            args = SimpleNamespace(out=out, data=archive, reference_run=reference, device=0, batch_size=None,
                                   preset=baseline.CTRGCN_24, shutdown=False,
                                   audit_frame_copies=False, evaluate_all_copies=False)
            reference_config = baseline.read_config(SimpleNamespace(**dict(vars(args), out=reference,
                                                                          preset='clean-24')))
            reference_receipt = {'epoch': 24, 'checkpoint': 'mamba.pt'}
            receipt = {'epoch': 24, 'checkpoint': 'ctrgcn.pt'}
            reference_report = reference / 'results_all_copies'
            with patch.object(baseline, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(baseline, 'evaluate_top1', return_value=80) as score, \
                    patch.object(torch.cuda, 'get_device_name', return_value='test GPU'), \
                    patch.object(baseline, 'load_completed_evaluation',
                                 return_value=(reference_config, reference_receipt, {}, 'mamba.pt')), \
                    patch.object(baseline, 'check_archive'), \
                    patch.object(baseline.subprocess, 'check_output', return_value='test revision'), \
                    patch.object(baseline, 'train', return_value=receipt) as train:
                with patch('feeders.feeder_ntu_frame300.window_starts', side_effect=[[n // 10] for n in FRAME_COUNTS]):
                    baseline.evaluate(reference_config, reference_receipt, reference_report,
                                      preset='clean-24', mask_all_copies=True)
                score.reset_mock()
                baseline.run(args)
                config = train.call_args.args[0]
                expected = dict(reference_config, model='model.ctrgcn.Model', work_dir=str(out / 'train'),
                                model_args={key: value for key, value in reference_config['model_args'].items()
                                            if not key.startswith('mamba_')})
                self.assertEqual(config, expected)
                self.assertEqual(config['model_args']['in_channels'], 9)
                self.assertEqual(train.call_args.kwargs['preset'], baseline.CTRGCN_24)
                self.assertEqual(score.call_count, len(FRAME_COUNTS))
                for count, call in zip(FRAME_COUNTS, score.call_args_list):
                    dataset = call.args[1]
                    self.assertEqual((dataset.count, dataset.starts[0], dataset.mask_all_copies),
                                     (count, count // 10, count > 0))
                args.batch_size = 16
                with self.assertRaisesRegex(ValueError, 'differs from the saved reference'):
                    baseline.run(args)
                train.assert_called_once()
            result = baseline.verify_all_copies_report(out / 'results', receipt)
            self.assertEqual(result['scores']['model'], baseline.CTRGCN_24)
            self.assertEqual(result['source_windows_sha256'], baseline.digest(reference_report / 'windows.npz'))

    def test_segment_presets_change_only_architecture_against_matched_budgets(self):
        args = SimpleNamespace(out=Path('candidate'), data=Path('NTU60_CS.npz'),
                               device=0, batch_size=None, preset='clean-18')
        for epochs, presets in ((18, baseline.SEGMENT_PRESETS), (24, baseline.SEGMENT_24_PRESETS)):
            args.preset = f'clean-{epochs}'
            locked = baseline.read_config(args)
            for preset, options in presets.items():
                with self.subTest(preset=preset):
                    args.preset = preset
                    config = baseline.read_config(args)
                    expected = dict(locked, model='model.ctrgcn_mamba_segment.Model',
                                    model_args=dict(locked['model_args'], **options))
                    self.assertEqual(config, expected)

    def test_clean24_reuses_saved_clean18_windows_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            reference, out = root / 'clean18', root / 'clean24'
            (reference / 'train').mkdir(parents=True)
            out.mkdir()
            receipt18 = {'epoch': 18, 'checkpoint': 'base18.pt', 'data_sha256': 'test-data'}
            receipt24 = dict(receipt18, epoch=24, checkpoint='base24.pt')
            baseline.json_write(reference / 'train/completed.json', receipt18)
            config = {'seed': 1, 'num_epoch': 24, 'model': 'model.ctrgcn_mamba.Model'}
            args = SimpleNamespace(out=out, preset='clean-24', reference_run=reference, shutdown=False,
                                   audit_frame_copies=False, evaluate_all_copies=True)
            with patch.object(baseline, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(baseline, 'evaluate_top1', return_value=80) as score, \
                    patch.object(baseline, 'load_completed_evaluation', return_value=(config, receipt24, {}, 'base24.pt')), \
                    patch.object(baseline, 'train') as train, \
                    patch.object(torch.cuda, 'get_device_name', return_value='test GPU'):
                reference_report = reference / 'results_all_copies'
                with patch('feeders.feeder_ntu_frame300.window_starts', side_effect=[[n // 10] for n in FRAME_COUNTS]):
                    baseline.evaluate({'seed': 1}, receipt18, reference_report,
                                      preset='clean-18', mask_all_copies=True)
                score.reset_mock()
                baseline.run(args)
                train.assert_not_called()
                for count, call in zip(FRAME_COUNTS, score.call_args_list):
                    self.assertEqual(call.args[1].starts[0], count // 10)
                self.assertEqual(score.call_count, len(FRAME_COUNTS))
                score.reset_mock()
                baseline.run(args)
                score.assert_not_called()
            result = baseline.verify_all_copies_report(out / 'results_all_copies', receipt24)
            self.assertEqual(result['source_windows_sha256'], baseline.digest(reference_report / 'windows.npz'))

    def test_readout_evaluation_uses_exact_reference_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            archive = out / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            reference, report = out / 'reference.npz', out / 'candidate'
            np.savez(reference, samples=feeder.sample_name,
                     **{f'frames_{count}_seed_2026': [count // 10] for count in FRAME_COUNTS})
            receipt = {'checkpoint': 'candidate.pt'}
            with patch.object(baseline, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(baseline, 'evaluate_top1', return_value=80) as evaluate, \
                    patch.object(torch.cuda, 'get_device_name', return_value='test GPU'):
                baseline.evaluate({'seed': 1}, receipt, report, preset='reliable-readout-local',
                                  mask_all_copies=True, reference_windows=reference)
            for count, call in zip(FRAME_COUNTS, evaluate.call_args_list):
                dataset = call.args[1]
                self.assertEqual(dataset.count, count)
                self.assertEqual(dataset.starts[0], count // 10)
                self.assertEqual(dataset.mask_all_copies, count > 0)
            result = baseline.verify_report(report, receipt)
            self.assertEqual(result['source_windows_sha256'], baseline.digest(reference))
            self.assertEqual(result['scores']['model'], 'reliable-readout-local')

    def test_one_hour_changes_the_epoch_schedule_only(self):
        args = SimpleNamespace(out=Path('baseline'), data=Path('NTU60_CS.npz'),
                               device=0, batch_size=None, preset='standard')
        standard = baseline.read_config(args)
        args.preset = 'one-hour'
        short = baseline.read_config(args)
        self.assertEqual(short, dict(standard, num_epoch=7, warm_up_epoch=1, step=[4, 6]))
        self.assertEqual(standard['num_epoch'], 65)
        self.assertEqual(short['model_args']['in_channels'], 9)
        self.assertTrue(short['train_final_only'])

    def test_clean_presets_preserve_input_and_use_fresh_training_schedules(self):
        args = SimpleNamespace(out=Path('baseline'), data=Path('NTU60_CS.npz'),
                               device=0, batch_size=None, preset='standard')
        standard = baseline.read_config(args)
        for epochs, steps in ((12, [7, 10]), (18, [10, 15]), (24, [13, 20])):
            with self.subTest(epochs=epochs):
                args.preset = f'clean-{epochs}'
                clean = baseline.read_config(args)
                self.assertEqual(clean, dict(standard, num_epoch=epochs, warm_up_epoch=1, step=steps))
                self.assertTrue(clean['train_final_only'])
                self.assertFalse(clean.get('weights'))

    def test_continue20_uses_the_verified_epoch12_weights_and_schedule(self):
        import yaml

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            original = workspace / 'clean12'
            train = original / 'train'
            train.mkdir(parents=True)
            args = SimpleNamespace(out=original, data=workspace / 'ntu.npz',
                                   device=0, batch_size=None, preset='clean-12')
            clean12 = baseline.read_config(args)
            snapshot, checkpoint = train / 'launch.yaml', train / 'runs-12-15024.pt'
            snapshot.write_text(yaml.safe_dump(clean12), encoding='utf-8')
            checkpoint.write_bytes(b'model weights')
            baseline.json_write(train / 'completed.json', dict(epoch=12, checkpoint=str(checkpoint),
                                launch_config_sha256=baseline.digest(snapshot), data_sha256='ntu',
                                checkpoint_sha256=baseline.digest(checkpoint)))
            args.preset, args.out = 'continue-clean-20', workspace / 'clean20'
            with patch.object(baseline, 'CLEAN12_OUT', original):
                config = baseline.read_config(args, data_sha256='ntu')
                self.assertEqual(config, dict(clean12, work_dir=str(args.out / 'train'), weights=str(checkpoint),
                                             start_epoch=12, num_epoch=20, warm_up_epoch=0, base_lr=0.001,
                                             lr_decay_rate=0.25, step=[17]))
                args.preset = 'rotate-clean-18'
                rotated = baseline.read_config(args, data_sha256='ntu')
                self.assertEqual(rotated, dict(config, num_epoch=18, base_lr=0.0005, step=[16],
                                              train_feeder_args=dict(config['train_feeder_args'], rotation_radians=0.2)))
                self.assertEqual(rotated['test_feeder_args'], clean12['test_feeder_args'])
                checkpoint.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'inputs differ'):
                    baseline.read_config(args, data_sha256='ntu')

    def test_clean18_only_evaluates_zero_frames_and_writes_a_verified_report(self):
        self.check_clean_only_evaluation(18)

    def test_clean24_only_evaluates_zero_frames_and_writes_a_verified_report(self):
        self.check_clean_only_evaluation(24)

    def check_clean_only_evaluation(self, epochs):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            archive = out / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            report = out / 'results'
            receipt = {'checkpoint': f'runs-{epochs}-final.pt', 'epoch': epochs}
            with patch.object(baseline, 'load_evaluation', return_value=(None, feeder, None)), \
                    patch.object(baseline, 'evaluate_top1', return_value=85.5) as score, \
                    patch('torch.cuda.get_device_name', return_value='test GPU'):
                baseline.evaluate({'seed': 1}, receipt, report, preset=f'clean-{epochs}')
            score.assert_called_once()
            self.assertEqual(score.call_args.args[1].count, 0)
            result = baseline.verify_report(report, receipt)
            self.assertEqual(result['frame_counts'], [0])
            self.assertEqual(result['mask_seeds'], [])
            self.assertEqual(result['scores']['frames_0'], 85.5)
            self.assertNotIn('occluded_mean', result['scores'])

    def test_clean18_checkpoint_evaluates_six_lengths_without_entering_training(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            archive = out / 'ntu.npz'
            xyz = skeleton().transpose(1, 3, 2, 0).reshape(1, 30, 150)
            np.savez(archive, x_test=xyz, y_test=[[1]])
            feeder = Feeder(archive, split='test')
            receipt = {'epoch': 18, 'checkpoint': 'runs-18-22536.pt'}
            checkpoint = out / 'train' / receipt['checkpoint']
            args = SimpleNamespace(out=out, preset='clean-18', shutdown=False, audit_frame_copies=False,
                                   evaluate_all_copies=True)
            with patch.object(baseline, 'load_completed_evaluation', return_value=({'seed': 1}, receipt, {}, checkpoint)), \
                    patch.object(baseline, 'load_evaluation', return_value=(None, feeder, None)) as load, \
                    patch.object(baseline, 'evaluate_top1', side_effect=[86, 80, 70, 60, 50, 40]) as score, \
                    patch.object(baseline, 'train') as train, patch('torch.cuda.get_device_name', return_value='test GPU'):
                baseline.run(args)
            train.assert_not_called()
            load.assert_called_once_with({'seed': 1}, checkpoint, test_samples=baseline.SPLIT_SIZES['test'])
            self.assertFalse((out / 'results').exists())
            datasets = [call.args[1] for call in score.call_args_list]
            self.assertEqual([item.count for item in datasets], list(FRAME_COUNTS))
            self.assertEqual([item.mask_all_copies for item in datasets], [False, True, True, True, True, True])
            for dataset in datasets:
                np.testing.assert_array_equal(dataset.starts, window_starts(1, dataset.count, 2026))
            result = baseline.verify_report(out / 'results_all_copies', receipt)
            self.assertEqual(result['frame_counts'], list(FRAME_COUNTS))
            self.assertEqual(result['mask_seeds'], [2026])
            self.assertEqual(result['scores']['frames_0'], 86)
            self.assertEqual(result['scores']['occluded_mean'], 60)
