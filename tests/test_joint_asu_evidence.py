import unittest
import numpy as np
import torch

from feeders.joint_noise import perturb
from model.joint_asu_v4 import MotionOnly, Model
from tools import run_joint_asu_evidence as run
from test_joint_asu_pilot import stubs


class EvidenceTests(unittest.TestCase):
    def test_motion_only_is_single_without_correction(self):
        with stubs():
            torch.manual_seed(7)
            x = torch.randn(2, 3, 64, 25, 2)
            only = MotionOnly().eval()
            other = Model().eval()
            other.load_state_dict(only.state_dict())
            self.assertFalse(any(p.requires_grad for p in only.consistency.parameters()))
            y = only(x)
            y.square().sum().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
                                for p in only.motion.parameters()))
            with torch.no_grad():
                for p in only.consistency.parameters():
                    p.fill_(1.)
                torch.testing.assert_close(only(x), y)
                self.assertFalse(torch.allclose(y, other(x, 'scan')))
                for block in only.motion:
                    block.mix.weight.zero_()
                torch.testing.assert_close(only(x), other(x, 'standard'))

    def test_per_clip_noise_and_replay(self):
        x = torch.randn(3, 3, 64, 25, 2)
        x[1, :, :, :, 1] = 0.
        for cond in ('gauss_05', 'velocity', 'shift_40', 'rotate_arm'):
            a = perturb(x, [10, 11, 12], cond)
            torch.testing.assert_close(a, perturb(x, [10, 11, 12], cond, seed=2026))
            b = perturb(x, [10, 11, 12], cond, seed=2027)
            self.assertFalse(torch.equal(a, b))
            self.assertFalse(b[1, :, :, :, 1].any())
            torch.testing.assert_close(b[1:], perturb(x[1:], [11, 12], cond, seed=2027))
            torch.testing.assert_close(perturb(x, [10, 11, 12], 'clean', seed=2028), x)

    def test_paired_estimates_and_interaction(self):
        labels = np.arange(8)
        pred = {f'{c}_{key}': labels.copy() for c in run.pilot.CONDITIONS for key in run.NAMES}
        for c in run.GROUPS['gauss_mean']:
            pred[c+'_baseline'][:6] += 1
            pred[c+'_feature_trained'][:4] += 1
            pred[c+'_motion_only'][:5] += 1
            pred[c+'_single_trained'][:1] += 1
        pred['clean_feature_trained'][:1] += 1
        hits = run.correct(pred, labels, run.NAMES)
        summary, effects = run.report(hits, 'toy')
        row = next(s for s in summary if s['condition'] == 'gauss_mean')
        self.assertEqual(row['combined'], 87.5)
        self.assertEqual(row['motion_after_feature_pp'], 37.5)
        effects = {r['contrast']: r['delta_pp'] for r in effects if r['condition']=='gauss_mean'}
        self.assertEqual(effects['gain_adjusted_for_clean'], 25)
        self.assertEqual(effects['motion_vs_base'], 12.5)
        self.assertEqual(effects['interaction'], 25)
        pred['clean_baseline'][0] = 60
        with self.assertRaises(ValueError):
            run.correct(pred, labels, run.NAMES)

    def test_levels_not_independent_samples(self):
        v = np.tile([0., 1., -1., 1., 0.], (3, 1))
        d = run.bootstrap(np.stack((v[0], v.mean(0))), repeats=200)
        np.testing.assert_array_equal(d[0], d[1])
        np.testing.assert_array_equal(run.bootstrap(np.ones((1, 5))), [[100., 100., 100.]])
