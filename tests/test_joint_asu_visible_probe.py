import unittest

import numpy as np
import torch

from test_joint_asu_pilot import stubs
from model.joint_asu import Model as Backbone
from model.joint_visible import Model, tree_order
from tools import run_joint_visible_probe as probe


class VisibleProbeTest(unittest.TestCase):
    def test_mask_and_residual_controls(self):
        with stubs(), torch.inference_mode():
            torch.manual_seed(1)
            full = Model().eval()
            base = Backbone().eval()
            base.load_state_dict({k: full.state_dict()[k] for k in base.state_dict()})
            p = probe.Interventions(base, full)
            x = torch.randn(2, 3, 64, 25, 2)
            clean = p(x, 'standard')
            torch.testing.assert_close(clean, p(x, 'mask_only'))
            x[0, :, :, :, 1] = 0
            torch.testing.assert_close(p(x, 'empty_only'), p(x, 'mask_only'))
            x = probe.exp.hide(x, 'hands')
            orig = p(x, 'standard')
            masked = p(x, 'mask_only')
            self.assertFalse(torch.allclose(masked, p(x, 'empty_only')))
            torch.testing.assert_close(p(x, 'no_space'), masked)
            torch.testing.assert_close(p(x, 'standard'), orig)
            # Zero spatial output is the independent reference for no_space.
            full.spatial_mamba.out_proj.weight.zero_()
            torch.testing.assert_close(p(x, 'visible'), masked, atol=1e-5, rtol=1e-5)
            self.assertFalse(base.blocks[1]._forward_hooks)
            self.assertFalse(full.blocks[1].spatial._forward_hooks)

    def test_orders_are_isolated(self):
        with stubs(), torch.inference_mode():
            torch.manual_seed(2)
            full = Model().eval()
            p = probe.Interventions(Backbone().eval(), full)
            x = probe.exp.hide(torch.randn(1, 3, 64, 25, 2), 'torso')
            original = p(x, 'visible')
            for key, order in probe.SHUFFLES.items():
                self.assertEqual(sorted(order), list(range(25)))
                shuffled = p(x, key)
                self.assertFalse(torch.equal(original, shuffled))
                torch.testing.assert_close(full.order, tree_order())
            torch.testing.assert_close(p(x, 'visible'), original)

    def test_summary_and_clean_adjustment(self):
        pred = {k: np.zeros((6, 10), dtype=int) for k in probe.MODES}
        pred['standard'][0] = 1
        pred['standard'][3] = 1
        pred['random_2026'][:] = 1
        rows, pairs = probe.report(pred, np.zeros(10, dtype=int))
        self.assertEqual(rows[-2]['standard'], 80.)
        self.assertEqual(rows[-1]['standard'], 100.)
        self.assertAlmostEqual(rows[-2]['random_mean'], 200/3, places=4)
        gain = {r['condition']: r['delta_pp'] for r in pairs
                if r['contrast'] == 'visible_vs_standard'}
        self.assertEqual(gain['part_mean'], 20.)
        self.assertEqual(gain['part_mean_minus_clean'], -80.)
        pred['fixed'][1, 1] = 60
        with self.assertRaises(ValueError):
            probe.report(pred, np.zeros(10, dtype=int))
