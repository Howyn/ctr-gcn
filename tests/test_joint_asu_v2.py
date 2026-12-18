import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import joint_asu_v2 as v2
from tools import run_joint_asu_v2 as runner
from test_joint_asu_pilot import TinyMamba, stubs


class TestResidualPilot(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_reference_preserves_level_and_unused_slots(self):
        x = torch.ones(2, 3, 16)
        r = torch.rand(2, 1, 16)
        valid = torch.ones_like(r)
        torch.testing.assert_close(v2.correct(x, r, valid), x)
        x[:, :, 8] = 10
        valid[1] = 0
        r[0, :, 8] = 0
        out = v2.correct(x, r, valid)
        self.assertTrue((out[0, :, 8] < x[0, :, 8]).all())
        torch.testing.assert_close(out[1], x[1])
        torch.testing.assert_close(v2.correct(x, torch.ones_like(r), valid), x)

    def test_scan_identity_and_raw_direct_path(self):
        with stubs():
            m = TinyMamba(8, 4)
            raw = v2.prepare_scan(m, torch.randn(3, 16, 8))
            active = torch.ones(3, 1, 16)
            expected = v2.joint_scan(m, raw, None)
            for mode in ('value', 'controls', 'full'):
                actual = v2.corrected_scan(m, raw, active, active, mode)
                torch.testing.assert_close(actual, expected)
            no_read = raw._replace(read=torch.zeros_like(raw.read))
            actual = v2.corrected_scan(m, no_read, active * .2, active, 'full')
            skip = raw.current * m.D[None, :, None] * F.silu(raw.gate)
            torch.testing.assert_close(actual, m.out_proj(skip.transpose(1, 2)))

    def test_all_modes_and_training(self):
        with stubs():
            model = v2.Model()
            x = torch.randn(2, 3, 64, 25, 2)
            x[0, :, :, :, 1] = 0
            y = model(x)
            F.cross_entropy(y, torch.tensor([4, 18])).backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())
            self.assertTrue(model.consistency.adjust[-1].weight.grad.count_nonzero())
            model.eval()
            with torch.no_grad():
                for arm, mode in runner.VARIANTS.values():
                    if arm == 'v1':
                        continue
                    self.assertTrue(model(x[:1], mode).isfinite().all())
                capture = []
                for mode in runner.MODES:
                    model(x[:1], mode, capture)
                self.assertEqual(len(capture), 4)
                torch.testing.assert_close(capture[3], capture[3].nan_to_num())
                self.assertFalse(torch.equal(capture[1], capture[3]))

    def test_replay_and_metrics(self):
        pred = {f'{c}_{k}': np.array([0, 1, 2]) for c in runner.pilot.CONDITIONS
                for k in runner.VARIANTS}
        labels = np.array([0, 1, 2])
        pred['gauss_05_features'] = np.zeros(3)
        _, rows = runner.pilot.comparisons(pred, labels, runner.VARIANTS)
        self.assertAlmostEqual(rows[-2]['full_vs_features_pp'], 200/9)
        self.assertAlmostEqual(rows[-2]['interaction_pp'], 200/9)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'old'
            dst = Path(tmp)/'new'
            for directory in (src, dst):
                directory.mkdir()
                np.save(directory/'drift_source_ids.npy', labels)
                np.savez(directory/'predictions.npz', labels=labels, source=labels, **pred)
            self.assertEqual(sum(runner.check_replay(src, dst).values()), 0)
            pred['clean_baseline'] = np.zeros(3)
            np.savez(dst/'predictions.npz', labels=labels, source=labels, **pred)
            with self.assertRaisesRegex(RuntimeError, 'disagreement'):
                runner.check_replay(src, dst)
