import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model import joint_asu_v4 as v4
from tools import run_joint_asu_v4 as runner
from test_joint_asu_pilot import stubs, asu


class MotionTests(unittest.TestCase):
    def test_lag_support_no_wrap_and_no_dc_response(self):
        layer = v4.MotionSelection(12)
        x = torch.ones(2, 12, 16)
        torch.testing.assert_close(layer.contrasts(x), torch.zeros_like(x))
        x[0, :, 0] = 3
        for single, expected in [(False, (1,2,4)), (True, (1,1,1))]:
            parts = layer.contrasts(x, single).chunk(3,1)
            for values, lag in zip(parts, expected):
                self.assertFalse(values[1].any())
                self.assertEqual(values[0,0].nonzero().flatten().tolist(), list(range(lag+1)))
                self.assertEqual(values[0,0,lag].item(), -1.)

    def test_shared_init_shapes_gradients_and_identity(self):
        with stubs():
            runner.pilot.reset()
            ref = v4.FeatureModel().eval()
            runner.pilot.reset()
            model = v4.Model().eval()
            for name, value in ref.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[name])
            self.assertEqual(sum(p.numel() for p in model.motion.parameters()), 39552)
            x = torch.randn(2, 3, 64, 25, 2)
            for mode in runner.ARMS:
                model.zero_grad(set_to_none=True)
                model(x, mode).square().sum().backward()
                for p in model.motion.parameters():
                    self.assertTrue(p.grad.isfinite().all() and p.grad.count_nonzero())
            with torch.no_grad():
                for layer in model.motion:
                    layer.mix.weight.zero_()
                for mode in ('full', 'single', 'write_only', 'selection_only'):
                    torch.testing.assert_close(model(x,mode), ref(x,'features'))
                torch.testing.assert_close(model(x,'scan'), ref(x,'standard'))

    def test_recurrent_effect_and_skip(self):
        with stubs():
            model = v4.Model()
            m = model.blocks[0].mamba
            args = asu.prepare_scan(m, torch.randn(4,16,64))
            h = []
            for kind in ('single', 'full', 'write_only', 'selection_only'):
                y = model.scan_block(0, args, None, None, 'full', h, kind)
                self.assertTrue(y.isfinite().all())
            self.assertFalse(torch.allclose(h[0],h[1]))
            self.assertFalse(torch.allclose(h[1],h[2]))
            self.assertFalse(torch.allclose(h[1],h[3]))
            # With a zero readout map only the original D*u, gate and projection remain.
            with torch.no_grad():
                m.x_proj.weight[-m.d_state:].zero_()
                raw = args._replace(read=torch.zeros_like(args.read))
                expected = asu.joint_scan(m, raw, None)
                actual = model.scan_block(0, raw, None, None, 'full', None, 'full')
                torch.testing.assert_close(actual, expected)

    def test_independent_control_contrasts(self):
        labels = np.arange(5)
        pred = {f'{c}_{key}': labels.copy() for c in runner.pilot.CONDITIONS
                for key in runner.VARIANTS}
        for c in ('gauss_02','gauss_05','gauss_10'):
            pred[c+'_feature_trained'] = (labels+1)%5
            pred[c+'_single_trained'][0] = 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            hashes = runner.report(pred, SimpleNamespace(label=labels), path)
            self.assertEqual(set(hashes), {'mamba_effect.csv','paired.csv'})
            data = np.genfromtxt(path/'mamba_effect.csv', names=True, delimiter=',', dtype=None,
                                 encoding='utf8')
            row = data[data['condition']=='gauss_mean'][0]
            self.assertEqual(row['feature_trained_pp'], 100)
            self.assertEqual(row['single_trained_pp'], 20)
            self.assertEqual(row['features_pp'], 0)
