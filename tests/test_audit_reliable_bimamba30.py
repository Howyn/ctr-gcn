"""Synthetic-only checks for the inference audit. Never call the shutdown helper."""
import io
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from feeders.feeder_reliable_bimamba import inputs
from test_reliable_bimamba30 import TinyClips, cpu_official_operators
from tools import audit_reliable_bimamba30 as audit

exp = audit.exp
CPU = torch.device('cpu')


class DummyStudent(torch.nn.Module):
    visible_weight = staticmethod(exp.Model.visible_weight)

    def __init__(self):
        super().__init__()
        self.fc = self.drop_out = torch.nn.Identity()

    def visible(self, x, mask):
        return mask.float().mean(-1)

    def pooled_features(self, x, confidence):
        vector = x[:, 0].mean((1, 2))
        return vector if confidence is None else vector + confidence.mean((2, 3))

    def forward(self, x, mask, confidence):
        return (self.pooled_features(x, confidence) +
                self.visible_weight(mask, confidence)[:, None] * self.visible(x, mask))


class AuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_original_windows_and_all_copies(self):
        raw = TinyClips('test').raw_sample(1)
        for level in audit.LEVELS[1:]:
            lengths = np.arange(1, 301)
            starts, counts = audit.windows_for(lengths, 'percent', level, 2026)
            self.assertTrue(np.all(starts + counts <= lengths))
            self.assertTrue(np.all(counts < lengths))
            self.assertEqual(counts[79], round(.8 * level))
        with self.assertRaises(ValueError):
            inputs(raw, 71, 10, original_window=True)
        with self.assertRaises(ValueError):
            inputs(raw, 37, 13)
        _, visible, _ = inputs(raw, 70, 10, original_window=True)
        self.assertEqual(int(visible.sum()), 70)
        raw[:, 80:240, :, 0] = raw[:, :160, :, 0] + .1
        data, visible, _ = inputs(raw, 117, 120, original_window=True)
        self.assertEqual(visible.sum(), 120)
        self.assertFalse(visible[0, 117:237].any())
        np.testing.assert_array_equal(data[:3, :60], data[:3, 240:])

    def test_mutations_and_detection(self):
        cases = audit.Cases(TinyClips('test'), np.array([40, 80]), [0, 20], [50, 30])
        pairs = list(audit.probe_inputs(cases, [0, 1], 1))
        self.assertFalse(any(a.any() for a in pairs[0][0]))
        self.assertTrue(pairs[1][0][0].any())

        def leak(raw, *args, **kwargs):
            x, obs, conf = inputs(raw, *args, **kwargs)
            x[:, 20, 0, 0] = raw[0, 20, 0, 0]
            return x, obs, conf

        with patch.object(audit, 'inputs', leak), self.assertRaisesRegex(ValueError, 'Hidden-coordinate'):
            list(audit.probe_inputs(cases, [1], 1))

    def test_reverse_intervention_matches_residuals(self):
        config = exp.backbone_config(next(exp.experiments(0)), 'ctrgcn')
        with cpu_official_operators(), torch.inference_mode():
            model = exp.Model(variant='full', **config['model_args']).eval()
            model.repair.project[-1].weight.normal_(0, .03)
            model.visible.classifier[-1].weight.normal_(0, .03)
            x = torch.randn(2, 9, 20, 25, 2)
            obs = torch.rand(2, 2, 20) > .5
            trust = torch.rand(2, 2, 20, 3)
            scores = audit.interventions(model, x, obs, trust)
            torch.testing.assert_close(scores['full'], model(x, obs, trust))
            torch.testing.assert_close(scores['uniform_both'], model(x, obs, torch.ones_like(trust)))
            with patch.object(model, 'repair', None):
                torch.testing.assert_close(scores['no_repair'], model(x, obs, trust))
            with patch.object(model, 'visible', None):
                torch.testing.assert_close(scores['no_visible'], model(x, obs, trust))
                with patch.object(model, 'repair', None):
                    torch.testing.assert_close(scores['neither'], model(x, obs, trust))

    def test_all_windows_resume_and_tamper(self):
        test = TinyClips('test')
        labels = np.array(test.label)
        _, lengths, origins = audit.fingerprint_split(test)
        job = next(exp.experiments(0))
        windows = {n: exp.window_starts(2, n, 2026) for n in audit.LEVELS}
        model = DummyStudent()
        with tempfile.TemporaryDirectory() as path, redirect_stdout(io.StringIO()):
            job.out = Path(path) / 'frame300_parallel30'
            src = Path(path) / 'reliable_bimamba30_full'
            src.mkdir()
            for n in audit.LEVELS:
                exp.json_write(src / f'frames_{n}.json',
                               dict(row=dict(samples=2, frames=n, top1=50., fully_hidden=0)))
            jobs = [('frames', n, s) for s in audit.SEEDS for n in audit.LEVELS if n or s == 2026]
            jobs += [('percent', n, 2026) for n in audit.LEVELS[1:]]

            def run_one(task):
                return audit.condition(job, model, CPU, test, lengths, origins, windows, *task, Path(path), 0)

            rows = [run_one(task) for task in jobs]
            self.assertEqual(len(rows), 21)
            self.assertEqual(rows[5]['fully_hidden'], 1)
            self.assertTrue(rows[5]['probes']['probed'])
            self.assertEqual(rows[-1]['fully_hidden'], 0)
            self.assertEqual(len(audit.make_summary(rows)), 9)
            report = audit.report(job, Path(path), rows,
                                  dict(train=2, test=2, zero=audit.zero_control(model, CPU, labels),
                                       saved_mean=50., duplicate_xyz=0, overlapping_ids=0))
            self.assertIn('replay_50', report)
            with patch.object(audit, 'predict', side_effect=AssertionError('recalculated')):
                self.assertEqual(rows[1], run_one(jobs[1]))
                (Path(path) / 'frames_10_2026.npz').write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError, 'Changed paired'):
                    run_one(jobs[1])

    def test_reanchor_and_net_changes(self):
        raw = TinyClips('test').raw_sample(1)
        hidden = audit.hidden_mask(80, 60, 30)
        shifted = audit.reanchor(raw, hidden)
        self.assertTrue(np.array_equal(shifted[:, 10, 1, 0], np.zeros(3)))
        self.assertFalse(shifted[..., 1].any())
        stats = audit.summarize_predictions(dict(full=np.array([1, 1, 0]), off=np.array([0, 0, 1])),
                                            np.array([1, 0, 0]))['off']
        self.assertEqual((stats['full_fixed'], stats['full_broken']), (2, 1))

    def test_shutdown_only_after_two_complete_reports(self):
        with tempfile.TemporaryDirectory() as path, ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            args = SimpleNamespace(out=Path(path), device=0, workers=0, shutdown=True)
            jobs = list(exp.experiments(0))
            for i, job in enumerate(jobs):
                job.out = args.out / str(i) / 'frame300_parallel30'
                job.out.mkdir(parents=True)
                job.data = job.out / 'data.npz'
                job.data.touch()
                job.split_sizes = dict(train=2, test=2)
                src = job.out.parent / 'reliable_bimamba30_full'
                src.mkdir()
                (src / 'completed.json').touch()
                (src / 'epoch30.pt').touch()
                windows = {n: exp.window_starts(2, n, 2026) for n in audit.LEVELS}
                np.savez(job.out / 'windows.npz', samples=TinyClips('test').sample_name,
                         **{f'frames_{n}_seed_2026': starts for n, starts in windows.items()})
                for n in audit.LEVELS:
                    exp.json_write(src / f'frames_{n}.json',
                                   dict(row=dict(samples=2, frames=n, top1=50., fully_hidden=0)))
            stack.enter_context(patch.object(exp, 'experiments', return_value=jobs))
            stack.enter_context(patch.object(exp, 'configured_feeder', side_effect=lambda cfg, s: TinyClips(s)))
            stack.enter_context(patch.object(exp, 'check_shutdown_command'))
            stack.enter_context(patch.object(torch.cuda, 'set_device'))
            stack.enter_context(patch.object(audit.os, 'sync', create=True))
            stop = stack.enter_context(patch.object(exp, 'request_shutdown'))
            stack.enter_context(patch.object(audit, 'load_source',
                                             return_value=(DummyStudent(), {}, {}, {'occluded_mean': 50.})))
            real = audit.audit_job
            def exercise(job, device, work, workers):
                return real(job, CPU, work, workers)
            stack.enter_context(patch.object(audit, 'audit_job', side_effect=exercise))
            with patch.object(audit, 'report', return_value='incomplete'), self.assertRaises(FileNotFoundError):
                audit.run(args)
            stop.assert_not_called()
            self.assertFalse((args.out / 'completed.json').exists())
            audit.run(args)
            stop.assert_called_once_with(exp.SHUTDOWN)
            files = audit.read_json(args.out / 'completed.json')
            for name in ('ntu60_xsub/summary.csv', 'ntu120_xset/summary.csv', 'REPORT.txt'):
                self.assertEqual(files[name], exp.digest(args.out / name))


if __name__ == '__main__':
    unittest.main()
