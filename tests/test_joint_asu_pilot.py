"""Small independent reference scans for machines without the Linux extensions."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from feeders.joint_noise import CONDITIONS, median_filter, perturb
from model import joint_asu as asu
from tools import run_joint_asu_pilot as pilot


class TinyMamba(nn.Module):
    def __init__(self, d_model, d_state, **kwargs):
        super().__init__()
        self.d_model, self.d_state, self.dt_rank = d_model, d_state, 4
        self.activation = 'silu'
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, 4, groups=d_model)
        self.x_proj = nn.Linear(d_model, 4 + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(4, d_model)
        self.A_log = nn.Parameter(torch.zeros(d_model, d_state))
        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)


def conv(x, weight, bias, activation):
    return F.silu(F.conv1d(F.pad(x, (3, 0)), weight[:, None], bias, groups=x.size(1)))


def scan(u, delta, A, b, c, delta_softplus):
    assert not delta_softplus
    state = 0.
    result = []
    for t in range(u.size(2)):
        dt = delta[:, :, t, None]
        state = torch.exp(dt * A) * state + dt * b[:, None, :, t] * u[:, :, t, None]
        result.append((state * c[:, None, :, t]).sum(-1))
    return torch.stack(result, -1)


def stubs():
    return patch.dict(sys.modules, {
        'mamba_ssm': types.SimpleNamespace(Mamba=TinyMamba),
        'causal_conv1d': types.SimpleNamespace(causal_conv1d_fn=conv),
        'mamba_ssm.ops.selective_scan_interface': types.SimpleNamespace(selective_scan_fn=scan),
    })


class PilotTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.x = torch.randn(3, 3, 64, 25, 2)
        self.x[0, :, :, :, 1] = 0

    def test_paired_noise_and_empty_actor(self):
        saved = self.x.clone()
        for name in CONDITIONS:
            y = perturb(self.x, [7, 1, 8], name)
            torch.testing.assert_close(y[1:], perturb(self.x[1:], [1, 8], name))
            self.assertFalse(y[0, :, :, :, 1].any())
            torch.testing.assert_close(saved, self.x)
            self.assertTrue(torch.isfinite(median_filter(y)).all())
        altered = (perturb(saved, [7, 1, 8], 'shift_40') - saved).norm(dim=1)
        self.assertEqual(int((altered[1, :, :, 0] > 0).sum()), 24)
        rotated = perturb(saved, [7, 1, 8], 'rotate_arm')
        for a, b in asu.inward:
            torch.testing.assert_close((rotated[:, :, :, a]-rotated[:, :, :, b]).norm(dim=1),
                                       (saved[:, :, :, a]-saved[:, :, :, b]).norm(dim=1))

    def test_cues(self):
        estimate = asu.Consistency()
        p = self.x.permute(0, 4, 2, 3, 1)[:, :, :1].repeat(1, 1, 64, 1, 1)
        torch.testing.assert_close(estimate(p, 'full'), torch.ones(p.shape[:-1]))
        p[:, 0, 8, 6] += 4
        self.assertTrue((estimate(p, 'full')[:, 0, 8, 6] < .5).all())
        self.assertTrue(torch.isfinite(estimate(p, 'motion')).all())

    def test_recurrence_matches_explicit_states_including_skip(self):
        with stubs():
            m = TinyMamba(8, 4)
            args = asu.prepare_scan(m, torch.randn(4, 12, 8))
            r = torch.rand(4, 1, 12)
            r[0] = 0
            r[1] = 1
            for write_only in (False, True):
                h = asu.trace_states(m, args, r, write_only)
                expected = (h * args.read.transpose(1, 2)[:, :, None]).sum(-1)
                expected += args.current.transpose(1, 2) * m.D
                expected = m.out_proj(expected * F.silu(args.gate.transpose(1, 2)))
                actual = asu.joint_scan(m, args, r, write_only)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual[1], asu.joint_scan(m, args, None)[1])
                self.assertFalse(h[0].any())
            d = torch.tensor([[[1., 4., 1.]]])
            hist, write = asu.steps(d, torch.tensor([[[1., .25, 1.]]]))
            torch.testing.assert_close(hist, torch.tensor([[[1., 1.75, 1.]]]))
            torch.testing.assert_close(write, torch.ones_like(d))

    def test_model_backward_and_trace(self):
        with stubs():
            net = asu.Model()
            states = []
            output = net(self.x[:2], 'full', states)
            self.assertEqual(states[0].shape, (100, 64, 64, 16))
            F.cross_entropy(output, torch.tensor([0, 1])).backward()
            self.assertTrue(net.consistency.adjust[-1].weight.grad.count_nonzero())
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in net.parameters()))
            with torch.no_grad():
                for arm, mode in pilot.VARIANTS.values():
                    self.assertEqual(net.eval()(self.x[:1], mode).shape, (1, 60))

    def test_metrics_and_invalid_results(self):
        labels = np.array([0, 1, 2])
        pred = {f'{cond}_{key}': np.array([0, 1, 0]) for cond in CONDITIONS for key in pilot.VARIANTS}
        pred['gauss_05_full'] = labels
        summary, paired = pilot.comparisons(pred, labels)
        self.assertEqual(paired[2]['fixed_errors'], 1)
        self.assertAlmostEqual(paired[-2]['full_vs_baseline_pp'], 100/9)
        self.assertAlmostEqual(summary[-1]['full'], 200/3)
        with tempfile.TemporaryDirectory() as folder:
            ds = types.SimpleNamespace(label=labels, indices=np.arange(3))
            np.savez(Path(folder)/'predictions.npz', labels=labels, source=ds.indices[::-1], **pred)
            with self.assertRaisesRegex(ValueError, 'split'):
                pilot.verify(Path(folder), ds, {})


if __name__ == '__main__':
    unittest.main()
