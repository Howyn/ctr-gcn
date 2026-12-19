import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from test_joint_asu_pilot import stubs
from model.ctrgcn import CTRGC
from tools import run_joint_part15 as job


class Part15Test(unittest.TestCase):
    def test_source_mask_blocks_bias_and_missing_value(self):
        torch.manual_seed(17)
        block = CTRGC(3, 8).eval()
        data = torch.randn(2, 3, 5, 25)
        seen = torch.ones(2, 25, dtype=torch.bool)
        seen[0, 8] = False
        a = torch.ones(25, 25)
        with torch.no_grad():
            block.conv3.bias.fill_(2.)
            torch.testing.assert_close(block(data, a), block(data, a, source_mask=torch.ones_like(seen)))
            data[0, :, :, 8] = 0.
            before = block(data, a, alpha=.3, source_mask=seen)
            unguarded = block(data, a, alpha=.3)
            self.assertFalse(torch.allclose(before[0], unguarded[0]))
            data[0, :, :, 8] = 99.
            after = block(data, a, alpha=.3, source_mask=seen)
            torch.testing.assert_close(before[0, :, :, seen[0]], after[0, :, :, seen[0]])
            torch.testing.assert_close(before[1], after[1])

    def test_clean_identity_empty_slots_and_120_classes(self):
        torch.manual_seed(29)
        with stubs(), torch.no_grad():
            x = torch.randn(2, 3, 64, 25, 2)
            x[0, :, :, :, 1] = 0
            for arm, cls in job.NEW.items():
                model = cls(120).eval()
                # Fresh CTR-GC scales graph messages by 1e-6. Use nonzero
                # normalized features and a measurable branch for this test.
                model.input_bn.bias.fill_(.25)
                for block in model.blocks[:2]:
                    block.spatial.bn.weight.fill_(1.)
                predictor = job.Evaluation(model)
                empty, original, source = job.VARIANTS[arm]
                ref = model(x, original)
                self.assertEqual(ref.shape, (2, 120))
                torch.testing.assert_close(predictor(x, empty), ref)
                torch.testing.assert_close(predictor(x, source), ref)
                hidden = job.exp.hide(x, 'hands')
                self.assertFalse(torch.allclose(predictor(hidden, source), model(hidden, original)))
                self.assertTrue(torch.isfinite(predictor(torch.zeros_like(x), source)).all())
                if arm == 'fixed':
                    torch.testing.assert_close(model(x, 'visible'), ref)

    def test_predeclared_selection_requires_both(self):
        pairs = ['guard_vs_matched', 'guard_fixed_vs_fixed']
        metrics = ['clean', 'part_mean', 'without_hands_mean']
        rows = [dict(contrast=p, condition=m, delta_pp=.4, lower95_pp=.1) for p in pairs for m in metrics]
        self.assertEqual(job.choose(rows)['full'], 'guard_fixed')
        for i, k, bad in [(0, 'delta_pp', -.3), (4, 'lower95_pp', 0.), (2, 'delta_pp', -.01)]:
            saved, rows[i][k] = rows[i][k], bad
            self.assertEqual(job.choose(rows)['full'], 'fixed')
            rows[i][k] = saved

    def test_120_predictions_and_receipt(self):
        labels = np.array([0, 119, 1])
        pred = {k: np.tile(labels, (6, 1)) for k in job.MODES}
        pred['fixed'][1:, 1] = 0
        rows, pairs = job.compare(pred, type('Dataset', (), {'label': labels}), 120, job.PAIRS)
        self.assertEqual(len(rows), 8)
        self.assertAlmostEqual(next(r['delta_pp'] for r in pairs if r['contrast'] == 'fixed_vs_matched'
                                    and r['condition'] == 'part_mean'), -100/3, places=4)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            job.initialize(folder, {'run': 1})
            job.record(folder, ['settings.json'])
            self.assertTrue(job.verified(folder, ['settings.json']))
            with self.assertRaises(ValueError):
                job.initialize(folder, {'run': 2})
            (folder/'settings.json').write_text('{}')
            with self.assertRaises(ValueError):
                job.verified(folder, ['settings.json'])
