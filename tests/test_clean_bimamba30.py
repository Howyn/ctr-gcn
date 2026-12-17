"""Synthetic tests. Official Mamba kernels are additionally checked on the server."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from feeders.feeder_ntu_frame300 import frame_features, interpolated_features
from model.ctrgcn import Model as CTRGCN
from model.ctrgcn_mamba_parallel import Model as Parallel
from test_reliable_bimamba30 import TinyClips
from test_robust_mamba import cpu_official_operators
from tools import run_clean_bimamba30 as exp


class ShortClean(TinyClips):
    def __getitem__(self, i):
        x, label, index = super().__getitem__(i)
        return x[:, :20], label, index


class CleanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.job = next(exp.experiments(0))
        self.config = exp.backbone_config(self.job, 'ctrgcn')

    def test_conditions_and_no_hidden_xyz_leak(self):
        self.assertEqual([round(exp.lr_at(self.config, i), 6) for i in (1, 2, 18, 19, 26, 27, 30)],
                         [.0125, .025, .025, .0025, .0025, .00025, .00025])
        with self.assertRaises(ValueError):
            exp.TestWindows(TinyClips('train'), [2, 2], 30, 'interp')
        feeder = TinyClips('test')
        raw = feeder.raw_sample(1)
        for mode in exp.MODES:
            data = exp.TestWindows(feeder, [0, 4], 50, mode)
            self.assertTrue(data[0][-1])
            x, trust, _, empty = data[1]
            self.assertFalse(empty)
            expected = (frame_features(raw, 4, 50, mask_all_copies=True) if mode == 'zero'
                        else interpolated_features(raw, 4, 50)[0])
            np.testing.assert_array_equal(x, expected)
            self.assertEqual(trust[0, 5, 2], float(mode == 'interp'))
            changed = raw.copy()
            changed[:, 4:54] *= -10
            with patch.object(feeder, 'raw_sample', return_value=changed):
                x2, trust2, _, _ = data[1]
            np.testing.assert_array_equal(x2, x)
            np.testing.assert_array_equal(trust2, trust)

    def test_weighting_and_clean_identity(self):
        r = torch.ones(1, 2, 300, 3)
        r[0, 1] = 0
        r[0, 0, 40:80, 2] = 0
        for t, w in exp.temporal_weights(r).items():
            stride = 300 // t
            self.assertEqual(w[0, :, 40//stride:80//stride].count_nonzero(), 0)
            torch.testing.assert_close(w.sum(2), torch.ones_like(w.sum(2)))
            torch.testing.assert_close(w[1], torch.full_like(w[1], 1. / t))
        x = torch.randn(2, 9, 20, 25, 2)
        r = torch.ones(2, 2, 20, 3)
        with cpu_official_operators(), torch.no_grad():
            for cls in (CTRGCN, Parallel):
                original = cls(**self.config['model_args']).eval()
                scores = exp.baseline_with_aux(original, x, exp.temporal_weights(r))
                torch.testing.assert_close(scores, original(x), atol=2e-4, rtol=1e-4)
            model = exp.Model(**self.config['model_args']).eval()
            self.assertNotIn('repair.missing', model.state_dict())
            torch.nn.init.normal_(model.repair.project[-1].weight, std=.03)
            for value in exp.ablations(model, x, r).values():
                torch.testing.assert_close(value, model(x), atol=2e-4, rtol=1e-4)
            r[0] = 0
            r[1, :, 5:10] = 0
            masked = exp.ablations(model, x, r)
            self.assertTrue(all(torch.isfinite(y).all() for y in masked.values()))
            self.assertFalse(torch.equal(masked['main'], masked['ungated']))
            self.assertFalse(torch.equal(masked['main'], masked['full']))

    def test_clean_training_restore_and_evaluation(self):
        cpu = torch.device('cpu')
        config = dict(self.config, num_worker=0, batch_size=2, num_epoch=2)
        settings = dict(split='tiny', config=config)
        with tempfile.TemporaryDirectory() as folder, cpu_official_operators(), redirect_stdout(io.StringIO()):
            out = Path(folder)
            self.job.out = out / 'baseline'
            self.job.out.mkdir()
            self.job.split_sizes = dict(test=2, train=2)
            exp.json_write(out / 'settings.json', settings)
            exp.write_csv(self.job.out / 'summary.csv', [
                dict(model=name+'_'+mode, train_seed=1, **{f'frames_{n}': 50. for n in exp.FRAME_COUNTS})
                for name in exp.BACKBONES for mode in exp.MODES])
            real_save = exp.atomic_save

            def interrupted(path, obj):
                real_save(path, obj)
                raise InterruptedError()

            with patch.object(exp, 'configured_feeder', return_value=ShortClean('train')):
                with patch.object(exp, 'atomic_save', side_effect=interrupted), self.assertRaises(InterruptedError):
                    exp.fit(settings, out, cpu)
                model = exp.fit(settings, out, cpu)
                self.assertGreater(model.repair.project[-1].weight.count_nonzero(), 0)
                with patch.object(exp, 'update', side_effect=AssertionError()):
                    exp.fit(settings, out, cpu)
            originals = dict(ctrgcn=CTRGCN(**config['model_args']).eval(),
                             parallel_mamba=Parallel(**config['model_args']).eval())
            windows = {n: [0, 3] for n in exp.FRAME_COUNTS}
            with patch.object(exp, 'checked_windows', return_value=(TinyClips('test'), windows)), \
                    patch.object(exp, 'load_baselines', return_value=originals):
                exp.evaluate(self.job, settings, {}, out, cpu, model)
                with patch.object(exp, 'score', side_effect=AssertionError()):
                    exp.evaluate(self.job, settings, {}, out, cpu, model)
            scores = exp.verify(out, settings)
            self.assertEqual(len(scores), 2)
            self.assertEqual(scores[0]['frames_0'], scores[1]['frames_0'])
            self.assertEqual(len(exp.read_csv(out/'summary.csv')), 18)
            (out/'comparison.csv').write_text('changed')
            with self.assertRaises(ValueError):
                exp.verify(out, settings)

    def test_never_shutdown_on_failed_verification(self):
        args = SimpleNamespace(device=0, shutdown=True, dataset='both')
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'check_shutdown_command'), \
                patch.object(exp.torch.cuda, 'set_device'), patch.object(exp, 'request_shutdown') as stop, \
                patch.object(exp, 'prepare', side_effect=lambda j, r: (j, {}, {}, Path(tmp))), \
                patch.object(exp.os, 'sync', create=True), patch.object(exp, 'verify') as verify:
            (Path(tmp)/'completed.json').touch()
            verify.side_effect = ValueError()
            with self.assertRaises(ValueError):
                exp.run(args, Path(tmp))
            stop.assert_not_called()
            verify.side_effect = None
            verify.return_value = ['ok']
            exp.run(args, Path(tmp))
            stop.assert_called_once_with(exp.SHUTDOWN)
            self.assertEqual(len(exp.read_json(Path(tmp)/'clean_bimamba30_both.json')), 2)


if __name__ == '__main__':
    unittest.main()
