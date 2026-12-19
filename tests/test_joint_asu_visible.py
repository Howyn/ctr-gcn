import unittest

import numpy as np
import torch

from test_joint_asu_pilot import stubs
from model.joint_visible import Model, observed, tree_order, joint_scan, prepare_scan
from tools.run_joint_visible import PARTS, hide, report


class VisibleTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_parts_and_actors(self):
        x = torch.ones(2, 3, 64, 25, 2)
        x[1, :, :, :, 0] = 0
        self.assertEqual(tree_order().tolist()[:5], [20, 1, 0, 12, 13])
        for part, joints in PARTS.items():
            mask = observed(hide(x, part))
            expected = torch.tensor([i not in joints for i in range(1, 26)])
            self.assertTrue(torch.equal(mask[[0, 1, 3]], expected.expand(3, -1)))
            self.assertFalse(mask[2].any())
        self.assertEqual(x[0].min(), 1.)

    def test_padding_matches_physical_removal_in_both_directions(self):
        with stubs(), torch.no_grad():
            model = Model().eval()
            y = torch.randn(4, 3, 25, 96)
            visible = torch.rand(4, 25) > .35
            visible[0] = False
            visible[1] = True
            visible[2, [0, 1, 20]] = False
            out = model.spatial_scan(y, visible, True)
            fixed = model.spatial_scan(y, visible, False)
            self.assertFalse(out[0].any())
            torch.testing.assert_close(out[1], fixed[1])
            self.assertGreater((out[2] - fixed[2]).abs().max(), 1e-5)
            reference = torch.zeros_like(y)
            m = model.spatial_mamba
            for actor in range(1, len(y)):
                order = model.order[visible[actor, model.order]]
                feat = y[actor].index_select(1, order)
                h = model.spatial_norm(feat)
                fwd = joint_scan(m, prepare_scan(m, h), None)
                rev = joint_scan(m, prepare_scan(m, h.flip(1)), None).flip(1)
                reference[actor].index_copy_(1, order, feat + (fwd+rev)*.5)
            torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)

    def test_network_gradient_and_clean_controls(self):
        with stubs():
            model = Model().eval()
            x = torch.randn(2, 3, 64, 25, 2)
            x[1, :, :, :, 0] = 0
            with torch.no_grad():
                torch.testing.assert_close(model(x), model(x, 'fixed'))
            model.train()
            model(hide(x, 'hands')).square().mean().backward()
            for module in [model.spatial_mamba, *(b.mamba for b in model.blocks)]:
                g = module.in_proj.weight.grad
                self.assertTrue(torch.isfinite(g).all() and g.count_nonzero())

    def test_clip_paired_means_and_stop(self):
        labels = np.zeros(20, dtype=int)
        wrong = np.ones((6, 20), dtype=int)
        right = np.zeros_like(wrong)
        pred = dict(standard=wrong, fixed=wrong, visible=right)
        pred['standard'][0] = pred['fixed'][0] = 0
        rows, pairs, checks = report(pred, labels)
        self.assertEqual(rows[-1]['vs_baseline_pp'], 100.)
        self.assertEqual(pairs[-1]['lower95_pp'], 100.)
        self.assertTrue(all(checks.values()))
        pred['fixed'] = right
        _, _, checks = report(pred, labels)
        self.assertFalse(checks['both_lower_bounds_positive'])
        self.assertFalse(checks['multiple_parts_each'])
