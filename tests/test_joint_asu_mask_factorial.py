import unittest

import numpy as np
import torch

from test_joint_asu_pilot import stubs
from tools import run_joint_mask_factorial as f


class MaskFactorialTest(unittest.TestCase):
    def test_switches_are_independent(self):
        seen = torch.tensor([[False, False], [True, False], [True, True]])
        masks = f.masks(seen)
        self.assertTrue(masks['off'].all())
        self.assertEqual(masks['empty'].tolist(), [[False, False], [True, True], [True, True]])
        self.assertEqual(masks['joint'].tolist(), [[True, True], [True, False], [True, True]])
        self.assertTrue(torch.equal(masks['both'], seen))
        self.assertTrue(torch.equal(masks['empty'] & masks['joint'], seen))

    def test_shared_prefix_replays_full_inference(self):
        with stubs(), torch.inference_mode():
            torch.manual_seed(5)
            x = torch.randn(2, 3, 64, 25, 2)
            x[0, :, :, :, 1] = 0
            for model, arm in [(f.Matched().eval(), 'matched'), (f.Model().eval(), 'fixed')]:
                # Make the empty slot carry a known signal before the output mask.
                # A zero-initialized BN can otherwise make both paths identical.
                model.blocks[1].bn.bias.fill_(.5)
                clean = f.infer(model, x)
                torch.testing.assert_close(clean['joint'], clean['off'])
                torch.testing.assert_close(clean['empty'], clean['both'])
                y = f.exp.hide(x, 'left_arm')
                outputs = f.infer(model, y)
                torch.testing.assert_close(outputs['both'], model(y, arm))
                torch.testing.assert_close(outputs['both'][1], outputs['joint'][1])
                torch.testing.assert_close(outputs['off'][1], outputs['empty'][1])
                self.assertFalse(torch.equal(outputs['both'][0], outputs['joint'][0]))
                self.assertFalse(torch.equal(outputs['both'][0], outputs['empty'][0]))

    def test_paired_effects_and_subgroups(self):
        counts = np.array([1, 1, 2, 2])
        pred = {a+'_'+m: np.zeros((6, 4), dtype=int) for a in f.ARMS for m in f.MODES}
        pred['standard'] = np.ones((6, 4), dtype=int)
        pred['matched_empty'][1:, :2] = 1
        pred['matched_off'][1:, :2] = 1
        pred['matched_joint'][1:, :1] = 1
        rows, pairs = f.report(pred, np.zeros(4, dtype=int), counts)
        mean = {(r['group'], r['contrast']): r['delta_pp'] for r in pairs
                if r['condition'] == 'part_mean'}
        self.assertEqual(mean['all', 'matched_both_vs_empty'], 50.)
        self.assertEqual(mean['all', 'matched_interaction'], 25.)
        self.assertEqual(mean['one', 'matched_both_vs_empty'], 100.)
        self.assertEqual(mean['two', 'matched_both_vs_empty'], 0.)
        self.assertEqual(mean['all', 'fixed_minus_matched_joint_gain'], -50.)
        self.assertEqual(len(rows), 3 * 8)
        archived = {k: pred[k+'_both'] for k in f.ARMS}
        f.check_replay(pred, counts, np.zeros(25), archived)
        pred['fixed_joint'][4, 3] = 1
        with self.assertRaisesRegex(ValueError, 'two-actor'):
            f.check_replay(pred, counts, np.zeros(25), archived)
        pred['fixed_joint'][4, 3] = 0
        pred['fixed_empty'][0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'clean'):
            f.check_replay(pred, counts, np.zeros(25), archived)
