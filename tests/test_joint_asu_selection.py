import unittest
import numpy as np
import torch
from model import joint_selection_probe as probe
from model.joint_asu_v2 import Model
from tools import run_joint_selection_probe as run
from test_joint_asu_pilot import stubs


class ProbeTests(unittest.TestCase):
    def test_shift_and_smooth(self):
        w = torch.tensor([[[.1,0.,.2,.6,0.]],[[0.,0.,0.,0.,0.]]])
        shifted = probe.shift_valid(w,w>0)
        torch.testing.assert_close(shifted.sort().values,w.sort().values)
        self.assertFalse(shifted[w==0].any())
        x = torch.tensor([[[1.,3.,1.,4.,1.]]])
        result = probe.smooth(x,torch.tensor([[[0.,1.,0.,0.,0.]]]))
        torch.testing.assert_close(result,torch.tensor([[[1.,2.,1.,4.,1.]]]))

    def test_identity_and_diagnostics(self):
        torch.manual_seed(1)
        with stubs(),torch.inference_mode():
            net = Model().eval()
            x = torch.randn(2,3,64,25,2)
            x[0,:,:,:,1] = 0
            saved = x.clone()
            cap = {}
            out = probe.probe(net,x,cap)
            torch.testing.assert_close(x,saved)
            self.assertEqual(tuple(out),probe.MODES)
            torch.testing.assert_close(out['baseline'],net(x,'standard'))
            torch.testing.assert_close(out['xyz'],net(x,'xyz'))
            self.assertFalse(cap['post'][25:50].any())
            self.assertFalse((cap['post'] == cap['shift']).all())
            torch.testing.assert_close(cap['post'].sort().values,cap['shift'].sort().values)
            diff,fields = run.diagnostic(cap,cap)
            self.assertTrue(torch.isfinite(diff).all())
            self.assertFalse(diff[:,fields.index('delta_post_drift')].any())
            self.assertTrue(all(y.shape==(2,60) and torch.isfinite(y).all() for y in out.values()))

    def test_clip_pairs_and_seeds(self):
        labels = np.zeros(8,dtype=int)
        pred = {run.key(s,c):np.zeros((len(labels),len(probe.MODES)),int) for s,c in run.CASES}
        for seed in run.SEEDS:
            for c in run.GAUSS:
                pred[run.key(seed,c)][:2,probe.MODES.index('xyz')] = 1
        pred['0_clean'][0,probe.MODES.index('delta_post')] = 1
        summary,rows = run.report(pred,labels)
        row = next(r for r in rows if r['model']=='delta_post' and r['reference']=='xyz')
        self.assertEqual(row['gauss_pp'],25.)
        self.assertEqual(row['adjusted_pp'],37.5)
        self.assertEqual(row['seed2028_pp'],25.)
        self.assertEqual(len([x for x in summary if x['condition']=='gauss_mean']),4)
        pred['0_clean'][0,0] = 60
        with self.assertRaises(ValueError):
            run.report(pred,labels)
