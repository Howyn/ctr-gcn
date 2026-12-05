"""Regression checks for the fixed NTU60 frame-occlusion study."""

import ast
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from feeders.feeder_ntu import Feeder
from feeders.frame_occlusion import effective_lengths, make_windows, mask_and_resize
from model.mamba_frame_state import (ScanInputs, check_standard_scan, isolate_gap, prepare_scan, scan, token_mask,
                                     token_observation_fraction)
from model.st_gcn_joint import Model
from tools import run_frame_occlusion
from tools.run_frame_occlusion import summarize
from tools.run_frame300_state_ablation import controlled_scan_precision, masked_pool


class FrameProtocolTests(unittest.TestCase):
    def test_development_and_validation_only_read_disjoint_training_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'train_only.npz'
            labels = np.eye(2)[np.repeat(np.arange(2), 10)]
            np.savez(archive, x_train=np.ones((20, 5, 150), dtype=np.float32), y_train=labels)
            development = Feeder(archive, split='development', p_interval=[1.0], window_size=64)
            validation = Feeder(archive, split='validation', p_interval=[1.0], window_size=64)
            self.assertEqual(len(development), 18)
            self.assertEqual(len(validation), 2)
            self.assertEqual(set(development.sample_name) & set(validation.sample_name), set())
            np.testing.assert_array_equal(effective_lengths(validation), [5, 5])
            self.assertEqual(validation[1][2], 1)

    def test_window_and_resizing_keep_the_tail_at_its_clean_position(self):
        lengths = np.array([5, 15, 100, 160])
        starts, widths = make_windows(lengths, 20, 2026)
        np.testing.assert_array_equal(widths, [5, 15, 20, 20])
        self.assertTrue(np.all(starts + widths <= np.minimum(lengths, 100)))
        np.testing.assert_array_equal(starts, make_windows(lengths, 20, 2026)[0])
        raw = np.ones((3, 100, 25, 2), dtype=np.float32)
        raw[:, 40:] = 3
        data, missing = mask_and_resize(raw, 64, 20, 20)
        np.testing.assert_array_equal(np.flatnonzero(missing), np.arange(20, 40))
        np.testing.assert_array_equal(data[:, missing], 0)
        np.testing.assert_array_equal(data[:, 40:], 3)
        data, missing = mask_and_resize(raw, 100, 20, 30)
        self.assertTrue(missing.any())
        np.testing.assert_array_equal(data[:, missing], 0)

    def test_final_only_training_never_evaluates_and_saves_only_final_epoch(self):
        path = Path(__file__).resolve().parents[1] / 'main.py'
        module = ast.parse(path.read_text(encoding='utf-8'))
        processor = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == 'Processor')
        start = next(node for node in processor.body if isinstance(node, ast.FunctionDef) and node.name == 'start')
        namespace = {}
        exec(compile(ast.Module(body=[start], type_ignores=[]), str(path), 'exec'), namespace)
        calls = []
        instance = SimpleNamespace(arg=SimpleNamespace(train_final_only=True, num_epoch=3),
                                   train=lambda epoch, save_model: calls.append((epoch, save_model)),
                                   print_log=lambda message: None)
        namespace['start'](instance)
        self.assertEqual(calls, [(0, False), (1, False), (2, True)])
        calls.clear()
        instance.arg.start_epoch, instance.arg.num_epoch = 12, 20
        namespace['start'](instance)
        self.assertEqual(calls, [(epoch, epoch == 19) for epoch in range(12, 20)])

    def test_stgcn_joint_forward(self):
        torch.set_num_threads(1)
        model = Model().eval()
        with torch.no_grad():
            result = model(torch.randn(2, 3, 64, 25, 2))
        self.assertEqual(result.shape, (2, 60))
        self.assertTrue(torch.isfinite(result).all())

    def test_summary_averages_masks_before_measuring_seed_variation(self):
        rows = [dict(model='mamba', train_seed=seed, frames=frames, top1=score)
                for seed, scores in enumerate(((90, 70, 80), (92, 80, 90)), 1)
                for frames, score in zip((0, 10, 10), scores)]
        per_seed, summary = summarize(rows, (0, 10))
        self.assertEqual([row['occluded_mean'] for row in per_seed], [75, 85])
        self.assertAlmostEqual(summary[0]['occluded_mean_std'], np.sqrt(50))


class HistoricalRunTests(unittest.TestCase):
    def test_historical_configs_require_epoch_65_and_the_matched_training_recipe(self):
        repository = Path(__file__).resolve().parents[1]
        for model, preset in (('ctr', 'fast128'), ('mamba', 'ctrgcn_mamba_fast128')):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                config_dir = repository / 'config/nturgbd-cross-subject'
                config = yaml.safe_load((config_dir / f'{preset}.yaml').read_text(encoding='utf-8'))
                config.update(seed=1, phase='train', optimizer='SGD', start_epoch=0, weights=None)
                train_dir = root / config['work_dir']
                train_dir.mkdir(parents=True)
                saved_config = train_dir / 'config.yaml'
                saved_config.write_text(yaml.safe_dump(config), encoding='utf-8')
                (train_dir / 'best.pt').write_bytes(b'best')
                args = SimpleNamespace(data=root / 'data/ntu/NTU60_CS.npz')
                with patch.object(run_frame_occlusion, 'ROOT', root):
                    with self.assertRaisesRegex(FileNotFoundError, 'epoch-65'):
                        run_frame_occlusion.historical_run(args, model, 1)
                    final = train_dir / 'runs-65-20345.pt'
                    final.write_bytes(b'final')
                    self.assertEqual(run_frame_occlusion.historical_run(args, model, 1)[1], final)
                    config['train_feeder_args']['joint_mask_prob'] = 0.25
                    saved_config.write_text(yaml.safe_dump(config), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, 'joint_mask_prob'):
                        run_frame_occlusion.historical_run(args, model, 1)


class StateUpdateTests(unittest.TestCase):
    def test_observed_fraction_is_per_actor_and_counts_all_missing_clips(self):
        xyz = torch.zeros(3, 3, 8, 2, 2)
        xyz[0, 0, :4, 1, 0] = 1
        xyz[0, 0, 1, 1, 1] = 1
        xyz[0, 0, 4:7, 1, 1] = 1
        xyz[1, 0, :2, 1, 0] = 1
        expected = torch.tensor([[1., 0.], [0.25, 0.75], [0.5, 0.], [1., 1.], [0., 0.], [0., 0.]])
        torch.testing.assert_close(token_observation_fraction(xyz, 2), expected)

    def test_prepare_scan_uses_time_contiguous_upstream_projection_layout(self):
        batch, length, model_dim, inner = 3, 5, 4, 6
        mamba = SimpleNamespace(in_proj=torch.nn.Linear(model_dim, 2 * inner),
                                conv1d=torch.nn.Conv1d(inner, inner, 3, groups=inner),
                                x_proj=torch.nn.Linear(inner, 5, bias=False),
                                dt_proj=torch.nn.Linear(1, inner),
                                dt_rank=1, d_state=2, activation='silu')
        tokens = torch.randn(batch, length, model_dim)
        conv = ModuleType('causal_conv1d')
        conv.causal_conv1d_fn = lambda *, x, **kwargs: x
        with patch.dict(sys.modules, {conv.__name__: conv}):
            inputs = prepare_scan(mamba, tokens)
        source, gate = mamba.in_proj(tokens).transpose(1, 2).chunk(2, dim=1)
        step, write, read = mamba.x_proj(source.transpose(1, 2)).split((1, 2, 2), dim=-1)
        torch.testing.assert_close(inputs.current, source)
        torch.testing.assert_close(inputs.gate, gate)
        torch.testing.assert_close(inputs.step_logits, (mamba.dt_proj(step) - mamba.dt_proj.bias).transpose(1, 2))
        torch.testing.assert_close(inputs.write, write.transpose(1, 2))
        torch.testing.assert_close(inputs.read, read.transpose(1, 2))
        for field in (inputs.current, inputs.gate, inputs.step_logits):
            self.assertEqual(field.stride(), (length, batch * length, 1))

    def test_scan_precision_disables_tf32_and_restores_it_even_after_failure(self):
        matmul = torch.backends.cuda.matmul
        previous = matmul.allow_tf32
        try:
            matmul.allow_tf32 = True
            with controlled_scan_precision():
                self.assertFalse(matmul.allow_tf32)
            self.assertTrue(matmul.allow_tf32)
            with self.assertRaisesRegex(RuntimeError, 'failing check'), controlled_scan_precision():
                raise RuntimeError('failing check')
            self.assertTrue(matmul.allow_tf32)
        finally:
            matmul.allow_tf32 = previous

    def test_write_only_freeze_and_duration_change_only_the_masked_recurrence(self):
        fake_kernel = ModuleType('mamba_ssm.ops.selective_scan_interface')
        calls = []

        def record(current, delta, transition, write, read, **kwargs):
            self.assertTrue(kwargs['delta_softplus'])
            torch.testing.assert_close(current, inputs.current)
            torch.testing.assert_close(read, inputs.read)
            torch.testing.assert_close(kwargs['z'], inputs.gate)
            torch.testing.assert_close(kwargs['D'], mamba.D)
            effective_step = torch.nn.functional.softplus(delta + kwargs['delta_bias'][None, :, None])
            calls.append((effective_step, write))
            return current

        fake_kernel.selective_scan_fn = record
        values = torch.ones(1, 1, 4)
        clean = ScanInputs(*(values for _ in range(5)))
        damaged = ScanInputs(*(2 * values for _ in range(5)))
        missing = token_mask(torch.tensor([[False] * 4 + [True] * 8 + [False] * 4]), 4, 1)
        inputs = isolate_gap(clean, damaged, missing)
        bias = torch.tensor([-1.25])
        mamba = SimpleNamespace(A_log=torch.zeros(1, 1), D=torch.ones(1),
                                dt_proj=SimpleNamespace(bias=bias), out_proj=torch.nn.Identity())
        fraction = torch.tensor([[1., 0., 0.25, 1.]])
        with patch.dict(sys.modules, {fake_kernel.__name__: fake_kernel}):
            scan(mamba, inputs, missing, 'freeze')
            scan(mamba, inputs, missing, 'duration')
            scan(mamba, inputs, missing, 'write_only')
            scan(mamba, inputs, None, 'standard', write_weight=fraction)
            scan(mamba, inputs, None, 'standard', delta_weight=fraction)
            scan(mamba, inputs, fraction == 0, 'freeze', write_weight=fraction)
        observed = torch.nn.functional.softplus(1 + bias).item()
        torch.testing.assert_close(calls[0][0], torch.tensor([[[observed, 0., 0., observed]]]))
        torch.testing.assert_close(calls[0][1], calls[1][1])
        torch.testing.assert_close(calls[1][1], torch.tensor([[[1., 0., 0., 1.]]]))
        step = torch.nn.functional.softplus(bias).item() / 16
        torch.testing.assert_close(calls[1][0], torch.tensor([[[observed, step, 3 * step, observed]]]))
        torch.testing.assert_close(calls[2][1], calls[0][1])
        torch.testing.assert_close(calls[2][0], torch.nn.functional.softplus(inputs.step_logits + bias))
        torch.testing.assert_close(calls[3][0], calls[2][0])
        torch.testing.assert_close(calls[3][1], torch.tensor([[[1., 0., 0.5, 1.]]]))
        torch.testing.assert_close(calls[4][0], calls[2][0] * fraction[:, None, :])
        torch.testing.assert_close(calls[4][1], inputs.write)
        torch.testing.assert_close(calls[5][0], calls[2][0].masked_fill(fraction[:, None, :] == 0, 0))
        torch.testing.assert_close(calls[5][1], calls[3][1])

    def test_masked_pool_keeps_person_average_and_falls_back_for_fully_missing_rows(self):
        tokens = torch.tensor([[[2.], [100.], [6.]], [[4.], [200.], [8.]],
                               [[1.], [2.], [3.]], [[4.], [5.], [6.]]])
        missing = torch.tensor([[False, True, False]] * 2 + [[True, True, True]] * 2)
        torch.testing.assert_close(masked_pool(tokens, missing, people=2), torch.tensor([[5.], [3.5]]))

    def test_standard_scan_check_uses_native_unfused_forward_and_rejects_disagreement(self):
        class MambaReference:
            use_fast_path = True

            def __call__(self, tokens):
                if self.use_fast_path:
                    raise RuntimeError('Expected the native unfused forward')
                return tokens

        mamba = MambaReference()
        tokens = torch.ones(1, 2, 3)
        check_standard_scan(mamba, tokens, tokens.clone())
        self.assertTrue(mamba.use_fast_path)
        with self.assertRaises(AssertionError):
            check_standard_scan(mamba, tokens, tokens + 0.02)
        self.assertTrue(mamba.use_fast_path)


if __name__ == '__main__':
    unittest.main()
