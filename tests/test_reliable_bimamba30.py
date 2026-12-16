"""Run the new model with differentiable CPU scan operators and synthetic NTU clips."""

from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from feeders.feeder_ntu_frame300 import visible_evidence_features
from feeders.feeder_reliable_bimamba import inputs, training_probabilities
from model.ctrgcn import Model as CTRGCN
from model.ctrgcn_reliable_bimamba import PARTS
from test_robust_mamba import cpu_official_operators
from tools import run_reliable_bimamba30 as exp


class TinyClips:
    def __init__(self, split):
        self.split = split
        self.label = [0, 1]
        self.sample_name = [f'{split}_{i}' for i in self.label]

    def __len__(self):
        return len(self.label)

    def raw_sample(self, i):
        raw = np.zeros((3, 300, 25, 2), dtype=np.float32)
        n = 40 + 40 * i
        raw[:, :n, :, 0] = np.random.default_rng(i).normal(size=(3, n, 25))
        return raw

    def __getitem__(self, i):
        return inputs(self.raw_sample(i), 0, 0)[0], self.label[i], i


class ReliableExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_same_input_and_no_false_anchors_at_repeat_boundary(self):
        raw = TinyClips('test').raw_sample(0)
        for count in exp.FRAME_COUNTS:
            x, observed, trust = inputs(raw, 0, count)
            original, _, valid, _ = visible_evidence_features(raw, 0, count)
            np.testing.assert_array_equal(x, original)
            np.testing.assert_array_equal(observed, valid)
            np.testing.assert_array_equal(trust[:, :40], trust[:, 40:80])
            self.assertFalse(trust[1].any())
            if 0 < count < 40:
                self.assertEqual(trust[0, 0, 0], 0)
                self.assertGreater(trust[0, 0, 1], 0)
                self.assertEqual(trust[0, 0, 2], 0)
            if count >= 40:
                self.assertFalse(trust.any() or observed.any() or x.any())
        _, _, trust = inputs(raw, 5, 10)
        self.assertGreater(trust[0, 5, 0], trust[0, 5, 1])
        self.assertLess(trust[0, 14, 0], trust[0, 14, 1])
        self.assertTrue(trust[0, 5:15, 2].all())

    def test_schedule_and_partition(self):
        self.assertEqual(sorted(v for group in PARTS for v in group), list(range(1, 26)))
        for epoch in range(1, 31):
            self.assertAlmostEqual(sum(training_probabilities(epoch)), 1.)
        self.assertEqual(training_probabilities(12)[0], 1.)
        self.assertEqual(training_probabilities(13)[0], .5)
        self.assertEqual(training_probabilities(30)[0], .30)
        np.testing.assert_allclose([exp.schedule(i)[0] for i in (1, 2, 18, 19, 26, 27, 30)],
                                   [.0125, .025, .025, .0025, .0025, .00025, .00025])
        with self.assertRaises(ValueError):
            exp.Windows.training(TinyClips('test'), 1, 1)

    def test_new_paths_start_at_backbone_and_receive_gradients(self):
        config = exp.backbone_config(next(exp.experiments(0)), 'ctrgcn')
        with cpu_official_operators(), patch.object(exp, 'BATCH', 2):
            torch.manual_seed(1)
            plain = CTRGCN(**config['model_args']).eval()
            x = torch.randn(2, 9, 20, 25, 2)
            mask, trust = torch.ones(2, 2, 20, dtype=torch.bool), torch.ones(2, 2, 20, 3)
            for variant in ('backbone', 'main', 'aux', 'full'):
                model = exp.student(config, variant, torch.device('cpu'))[0].eval()
                with torch.no_grad():
                    torch.testing.assert_close(model(x, mask, trust), plain(x))
            exp.probe(config, 'full', torch.device('cpu'), 1)

    def test_training_resume_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(cpu_official_operators())
            stack.enter_context(patch.object(exp, 'BATCH', 2))
            stack.enter_context(patch.object(exp, 'EPOCHS', 2))
            stack.enter_context(patch.object(exp, 'select_micro', return_value=2))
            stack.enter_context(patch.object(exp, 'configured_feeder', side_effect=lambda c, s: TinyClips(s)))
            job = list(exp.experiments(0))[1]
            job.out = Path(tmp) / 'frame300_parallel30'
            job.data = Path(tmp) / 'fake.npz'
            job.data.write_bytes(b'data')
            job.split_sizes = dict(train=2, test=2)
            config = exp.backbone_config(job, 'ctrgcn')
            config.update(num_worker=0)
            stack.enter_context(patch.object(exp, 'backbone_config', return_value=config))
            train = job.out / 'ctrgcn/train'
            train.mkdir(parents=True)
            launch = train / 'launch.yaml'
            launch.write_text(yaml.safe_dump(config), encoding='utf-8')
            weights = train / 'runs-30-1.pt'
            weights.write_bytes(b'fake teacher')
            cpu = torch.device('cpu')
            fake_teacher = CTRGCN(**config['model_args']).eval()
            mock = stack.enter_context(patch.object(exp, 'load_evaluation_model', return_value=(fake_teacher, cpu)))
            saved = dict(epoch=30, checkpoint=str(weights), checkpoint_sha256=exp.digest(weights),
                         launch_config_sha256=exp.digest(launch), data_sha256=exp.digest(job.data))
            windows = job.out / 'windows.npz'
            np.savez(windows, samples=TinyClips('test').sample_name, **{
                f'frames_{n}_seed_2026': exp.window_starts(2, n, 2026) for n in exp.FRAME_COUNTS})
            exp.json_write(job.out / 'suite.json', dict(split=job.split_name, mask_seed=2026,
                           mask_policy='all_copies', artifacts={'windows.npz': exp.digest(windows)},
                           backbones=dict(ctrgcn=saved)))
            prepared = exp.prepare(job, 'full', 'test', cpu)
            _, _, settings, _, out = prepared
            real_save = exp.atomic_save

            def interrupted(path, value):
                real_save(path, value)
                if path.name == 'resume.pt':
                    raise InterruptedError()

            with patch.object(exp, 'atomic_save', side_effect=interrupted):
                with self.assertRaises(InterruptedError):
                    exp.fit(*prepared, cpu)
            model = exp.fit(*prepared, cpu)
            mock.assert_called_once()
            exp.evaluate(job, config, settings, out, cpu, model)
            self.assertGreaterEqual(exp.verify(out, settings)['occluded_mean'], 0)
            with patch.object(exp, 'update', side_effect=AssertionError('must not retrain')):
                exp.fit(*prepared, cpu)
            (out / 'summary.csv').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                exp.verify(out, settings)
