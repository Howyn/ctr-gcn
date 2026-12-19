from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from model import joint_reliable as gated
from tools import run_joint_reliable as run
from test_joint_asu_pilot import stubs, scan


class ReliabilityTests(unittest.TestCase):
    def test_step_is_convex_blend_of_previous_and_candidate(self):
        x = torch.tensor([[[1., 4., 2.]]])
        b = torch.ones_like(x)
        a = torch.tensor([[-1.]])
        g = torch.tensor([[[1., 0., .25]]])
        expected = torch.tensor([[[1., 1., .75+.25*(2+np.exp(-1.))]]], dtype=x.dtype)
        traces = []
        y = gated.reference(x,b,a,b,b,g,traces)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(traces[0][...,0,0], y[:,0])
        torch.testing.assert_close(gated.reference(x,b,a,b,b,b), scan(x,b,a,b,b,False))

    def test_gradients(self):
        torch.manual_seed(4)
        args = (torch.randn(1,2,3), torch.rand(1,2,3), -torch.rand(2,2),
                torch.randn(1,2,3), torch.randn(1,2,3), torch.rand(1,2,3))
        self.assertTrue(torch.autograd.gradcheck(gated.reference,
                        tuple(x.double().requires_grad_() for x in args)))

    def test_xyz_control_and_gate_neutrality(self):
        with stubs():
            torch.manual_seed(1)
            a = gated.Base().eval()
            torch.manual_seed(1)
            b = gated.Model().eval()
            self.assertEqual(sum(t.numel() for t in b.strength), 320)
            x = torch.randn(2,3,64,25,2)
            x[0, :, :, :, 1] = 0
            with torch.no_grad():
                xyz, _, _ = gated.xyz_prior(b, x)
                self.assertFalse(xyz[0,:,:,:,1].any())
                old = a(x,'xyz')
                torch.testing.assert_close(b(x,'gate_off'), old)
                for g in b.strength:
                    g.fill_(-100.)
                torch.testing.assert_close(b(x), old, atol=3e-5, rtol=1e-4)

    def test_trainable_gate_in_each_block(self):
        with stubs():
            net = gated.Model(120)
            x = torch.randn(2,3,64,25,2)
            y = net(x)
            self.assertEqual(y.shape, (2,120))
            y.square().sum().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                and p.grad.count_nonzero() for p in net.strength))
            self.assertTrue(all(p.grad is None for p in net.consistency.parameters()))

    def test_paired_with_archived_xyz_and_gate_off(self):
        labels = np.arange(120)
        ds = SimpleNamespace(label=labels)
        pred = {f'{c}_{k}':labels.copy() for c in run.pilot.CONDITIONS for k in run.NEW}
        for c in run.study.GROUPS['gauss_mean']:
            pred[c+'_gate_off'][:30] += 1
        hits = run.new_hits(pred, ds, 120)
        for key in run.OLD:
            hits[key] = hits['gate_off'].copy()
        hits['xyz'][0,:12] = 0.
        rows, pairs = run.report(hits)
        row = next(r for r in rows if r['condition']=='gauss_mean')
        self.assertEqual(row['vs_gate_off_pp'], 25)
        adjusted = next(r for r in pairs if r['condition']=='gauss_mean'
                        and r['contrast']=='reliable_vs_xyz_adjusted_for_clean')
        self.assertEqual(adjusted['delta_pp'], 15)
        pred['clean_reliable'][2] = 120
        with self.assertRaises(ValueError):
            run.new_hits(pred,ds,120)

    @unittest.skipUnless(torch.cuda.is_available() and find_spec('triton'), 'Needs CUDA and Triton')
    def test_fused_forward_and_backward(self):
        from model.joint_reliable_triton import fused
        run.check_kernel(fused, torch.device('cuda'))
