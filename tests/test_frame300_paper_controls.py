"""CPU checks for window alignment, training, paired measurements and shutdown."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from feeders.feeder_ntu_frame300 import visible_evidence_features
from model.ctrgcn_mamba_gap_repair import BidirectionalGapRepair
from model.ctrgcn_visible_evidence import VisibleEvidence
from tools import run_frame300_paper_controls as p
from tools.frame300_paper_metrics import paired_mean


class TinySplit:
    split = 'train'

    def __init__(self):
        self.label = np.arange(24) % 3
        self.lengths = [66] * 20 + [12, 31, 50, 55]

    def __len__(self):
        return len(self.label)

    def raw_sample(self, i):
        data = np.zeros((3, 300, 25, 2), np.float32)
        n = self.lengths[i]
        data[:, :n, :, 0] = np.arange(1, n + 1)[None, :, None] / 50
        if i % 2 == 0:
            data[:, :n // 2, :, 1] = 1
        return data


class TinyTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(2)
        self.mamba = nn.Linear(2, 2)
        self.project = nn.Linear(2, 2)

    def readout(self, features, people):
        return self.project(features.mean(1).reshape(-1, people, 2).mean(1))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_branch = TinyTemporal()
        self.fc = nn.Linear(2, 3)
        self.num_class = 3

    def forward_features(self, x, return_early):
        tokens = x[:, :2, ::2].permute(0, 4, 1, 2, 3).flatten(0, 1)
        return tokens.mean((2, 3)).view(-1, 2, 2).mean(1), tokens

    def classify_features(self, x):
        return self.fc(x)

    def forward(self, x):
        base, _, features = p.branch_inputs(self, x)
        return p.classify_branch(self, base, features, 2)


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_nonwrapping_and_partial_gate(self):
        split = TinySplit()
        lengths = p.lengths(split)
        starts = p.original_starts(lengths, 50)
        np.testing.assert_array_equal(starts < 0, lengths <= 50)
        self.assertTrue((starts[starts >= 0] <= lengths[starts >= 0] - 50).all())
        raw = split.raw_sample(0)
        x, repaired, observed, alpha = visible_evidence_features(raw, 20, 30, original_window=True)
        self.assertEqual(alpha, .5)
        self.assertTrue(repaired[0, 20:50].all())
        self.assertFalse(observed[:, 66:].any())
        self.assertFalse(x[:, 20:50, :, 1].any())
        np.testing.assert_array_equal(x[:3, :66], x[:3, 66:132])
        with self.assertRaises(ValueError):
            visible_evidence_features(raw, 50, 30, original_window=True)
        self.assertEqual(visible_evidence_features(raw, 50, 30)[-1], 1)

    def test_cluster_estimate_uses_each_lengths_own_denominator(self):
        masks = np.ones((2, 100), bool)
        masks[1, 50:] = False
        delta = np.zeros((2, 100, 1))
        delta[:, :50] = 1
        point, low, high = paired_mean(masks, delta, draws=200)[0]
        self.assertEqual(point, 75)
        self.assertLess(low, point)
        self.assertGreater(high, point)

    def test_cpu_controls_and_resume(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out = Path(temp)
            test = TinySplit()
            config = dict(seed=1, batch_size=8, test_batch_size=8, num_worker=0,
                          amp=False, model_args={'num_class': 3})
            cpu = torch.device('cpu')
            ft = TinyModel()
            p.finetune(ft, test, config, cpu, out)
            history = p.read_csv(out / 'finetune.csv')
            self.assertEqual(len(history), 4)
            self.assertLess(int(history[2]['supervised']), len(test))
            expected = {k: v.clone() for k, v in ft.state_dict().items()}
            # Resume from epoch three with a fresh model and optimizer.
            (out / 'ft_epoch4.json').unlink()
            restored = TinyModel()
            p.finetune(restored, test, config, cpu, out)
            for k, tensor in restored.state_dict().items():
                torch.testing.assert_close(expected[k], tensor)
            model = TinyModel().eval().requires_grad_(False)
            forward = BidirectionalGapRepair(model.temporal_branch, use_reverse=False)
            p.train_repair(model, forward, p.RepairTrainingPairs(test), config, cpu)
            models = (model, TinyModel(), BidirectionalGapRepair(model.temporal_branch),
                      VisibleEvidence(25, 3), forward, ft)
            records = {}
            length = p.lengths(test)
            for mode in ('aligned', 'original'):
                for d in ([0] if mode == 'aligned' else []) + list(p.COUNTS):
                    starts = (p.original_starts(length, d) if mode == 'original'
                              else p.window_starts(len(test), d, 2026))
                    path = out / f'{mode}_{d}.npz'
                    cases = p.Cases(test, starts, d, mode == 'original')
                    p.evaluate(cases, length, models, config, cpu, path)
                    self.assertTrue(p.reusable(path))
                    rec = p.load_case(path, test, starts, length, d, 3)
                    records[mode, d] = rec
                    valid = starts >= 0
                    with np.load(path) as logs:
                        predicted = (logs['main'] + rec['gate'][:, None] * logs['delta']).argmax(1)
                    np.testing.assert_array_equal(predicted[valid], rec['full'][valid])
            p.report(out, records, draws=40)
            self.assertEqual(len(p.read_csv(out / 'summary.csv')), 24)
            rows = [r for r in p.read_csv(out / 'by_frame.csv') if r['frames'] == '50']
            self.assertEqual([r['samples'] for r in rows], ['24', '21', '21'])
            for row in p.read_csv(out / 'positions.csv'):
                if row['protocol'] == 'original' and row['position'] in ('wrap', 'all'):
                    self.assertEqual(row['samples'], '0')
            (out / 'finetune.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                p.reusable(out / 'finetune.pt')

    def test_shutdown_requires_both_reports_and_never_repeats(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(p, 'ROOT', Path(temp)), \
                patch.object(p, 'inspect', return_value=({}, {})), \
                patch.object(p, 'backbone_config'), patch.object(p, 'check_shutdown_command'), \
                patch.object(p, 'request_shutdown') as shutdown, patch.object(p.os, 'sync', create=True), \
                patch.object(p, 'verify_finished') as verify, patch.object(p.subprocess, 'check_output', return_value='rev'):
            jobs = list(p.experiments(0))
            for i, job in enumerate(jobs):
                job.out = Path(temp) / 'work_dir' / str(i) / 'source'
                folder = p.destination(job)
                folder.mkdir(parents=True)
                p.json_write(folder / 'verified.json', {})
                p.write_csv(folder / 'summary.csv', [dict(key=1)])
            with patch.object(p, 'bind', side_effect=lambda j, *args: p.destination(j)):
                verify.side_effect = [None, ValueError('failed')]
                with self.assertRaises(ValueError):
                    p.run(jobs, True)
                shutdown.assert_not_called()
                verify.side_effect = None
                p.run(jobs, True)
                p.run(jobs, True)
                shutdown.assert_called_once_with(p.SHUTDOWN)


if __name__ == '__main__':
    unittest.main()
