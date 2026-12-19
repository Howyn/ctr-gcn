import unittest

import numpy as np
import torch
from torch import nn

from test_joint_asu_pilot import stubs
from model.joint_complement import Complement, GROUPS, choose_part, batch_stats_only
from model.joint_visible import Matched, Model
from tools import run_joint_complement as run


class ComplementTest(unittest.TestCase):
    def test_part_choice_excludes_empty_slots_and_unavailable_groups(self):
        groups = torch.tensor([[i in part for i in range(1, 26)] for part in GROUPS.values()])
        self.assertTrue((groups.sum(0) == 1).all())
        features = torch.zeros(8, 1, 2, 25)
        visible = torch.ones(8, 25, dtype=torch.bool)
        visible[1] = False
        features[1, :, :, groups[1]] = 100
        features[0, :, :, groups[3]] = 1
        features[0, :, :, groups[0]] = .8  # more joints but lower mean
        features[2:4] = -1
        visible[4:6] = groups[0]
        features[4:6] = 2
        features[6, :, :, groups[0]] = 2
        features[7, :, :, groups[1]] = 3
        picked = choose_part(features, torch.ones(4, 1), visible, groups)
        self.assertEqual(picked.tolist(), [3, -1, -1, 1])

    def test_evaluation_is_identical_to_archived_controls(self):
        with stubs(), torch.no_grad():
            torch.manual_seed(7)
            control = Matched().eval()
            full = Complement().eval()
            ref = Model().eval()
            ref.load_state_dict(full.state_dict(), strict=True)
            control.load_state_dict({k: ref.state_dict()[k] for k in control.state_dict()})
            x = torch.randn(2, 3, 64, 25, 2)
            x[0, :, :, :, 1] = 0
            for part in ('clean', 'torso', 'hands'):
                y = run.exp.hide(x, part)
                torch.testing.assert_close(control(y), run.probe.masked_temporal(ref, y))
                torch.testing.assert_close(full(y), ref(y, 'fixed'))
            with self.assertRaises(RuntimeError):
                full.training_losses(x, torch.tensor([1, 2]))

    def test_shared_aux_gradient_one_bn_update_and_no_label_at_inference(self):
        with stubs():
            torch.manual_seed(1)
            model = Complement().train()
            x = torch.randn(3, 3, 64, 25, 2)
            x[1, :, :, :, 1] = 0
            x[2] = 0
            _, main, aux, chosen = model.training_losses(x, torch.tensor([2, 7, 8]))
            self.assertEqual(chosen[2].item(), -1)
            self.assertTrue(torch.isfinite(main) and torch.isfinite(aux))
            self.assertFalse(chosen.requires_grad)
            aux.backward()
            for weight in (model.spatial_mamba.in_proj.weight, model.blocks[0].mamba.in_proj.weight,
                           model.blocks[2].mamba.in_proj.weight, model.fc.weight):
                self.assertTrue(torch.isfinite(weight.grad).all() and weight.grad.count_nonzero())
            for layer in model.modules():
                if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    self.assertTrue(layer.track_running_stats)
                    self.assertEqual(layer.num_batches_tracked.item(), 1)
            with self.assertRaises(ValueError), batch_stats_only(model):
                raise ValueError('interrupt')
            self.assertTrue(model.input_bn.track_running_stats)
            _, _, aux, chosen = model.training_losses(torch.zeros_like(x), torch.zeros(3, dtype=torch.long))
            self.assertEqual(aux.item(), 0.)
            self.assertEqual(chosen.tolist(), [-1, -1, -1])

    def test_new_contrasts_and_adjustment(self):
        preds = {mode: np.zeros((6, 10), dtype=int) for mode in run.MODES}
        preds['fixed'][1:] = 1
        preds['matched'][:] = 1
        rows, pairs = run.probe.report(preds, np.zeros(10, dtype=int), modes=run.MODES,
                                       contrasts=run.PAIRS, shuffles=None)
        self.assertEqual(list(rows[0]), ['condition', *run.MODES])
        values = {(row['condition'], row['contrast']): row['delta_pp'] for row in pairs}
        self.assertEqual(values['part_mean', 'complement_vs_fixed'], 100.)
        self.assertEqual(values['part_mean_minus_clean', 'fixed_vs_matched'], -100.)
