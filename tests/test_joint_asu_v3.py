import unittest
from types import SimpleNamespace

import numpy as np
import torch

from model import joint_asu_v3 as v3
from tools import run_joint_asu_v3 as runner
from test_joint_asu_pilot import stubs


class TestWritePilot(unittest.TestCase):
    def test_independent_feature_control_and_gradients(self):
        with stubs():
            runner.pilot.reset()
            control = v3.v2.Model()
            runner.pilot.reset()
            model = v3.Model()
            for name, tensor in control.state_dict().items():
                torch.testing.assert_close(tensor, model.state_dict()[name])
            x = torch.randn(2, 3, 64, 25, 2)
            x[0, :, :, :, 1] = 0
            model(x).square().sum().backward()
            for p in model.write_residuals.parameters():
                self.assertTrue(p.grad.isfinite().all() and p.grad.count_nonzero())
            with torch.no_grad():
                # Match running statistics changed by the training-mode gradient check.
                for name, buf in control.named_buffers():
                    buf.copy_(model.get_buffer(name))
                control.eval()
                model.eval()
                base = control(x, 'features')
                torch.testing.assert_close(base, control(x, 'full', gain=0.))
                torch.testing.assert_close(control(x, 'full'), control(x, 'full', gain=1.))
                for p in model.write_residuals.parameters():
                    p.zero_()
                for mode in ('full','features','shrink','detail','constant'):
                    torch.testing.assert_close(model(x, mode), base)

    def test_writes_only(self):
        with stubs():
            model = v3.Model()
            m = model.blocks[0].mamba
            raw = v3.v2.prepare_scan(m, torch.randn(2, 16, 64))
            active = torch.ones(2, 1, 16)
            states = []
            model.scan_block(0, raw, active, active, 'full', states, 'adaptive')
            original = v3.trace_states(m, raw, None)
            torch.testing.assert_close(states[0], original)
            model.scan_block(0, raw, active*.25, active, 'full', states, 'adaptive')
            self.assertFalse(torch.equal(original, states[1]))
            no_read = raw._replace(read=torch.zeros_like(raw.read))
            actual = model.scan_block(0, no_read, active*.25, active, 'full', None, 'adaptive')
            torch.testing.assert_close(actual, v3.joint_scan(m, no_read, None))

    def test_paired_bootstrap_and_sweep(self):
        ds = SimpleNamespace(indices=np.arange(6), label=np.arange(6))
        pred = {f'{c}_{key}': ds.label.copy() for c in runner.pilot.CONDITIONS
                for key in runner.VARIANTS}
        for c in ('gauss_02','gauss_05','gauss_10'):
            pred[c+'_feature_trained'] = (ds.label+1)%6
        rows = runner.paired_rows(pred, ds.label, repeats=101)
        self.assertEqual(rows[-2]['feature_trained_lo'], 100)
        self.assertEqual(rows[-2]['features_hi'], 0)
        self.assertEqual(rows[-1]['feature_trained_pp'], 0)
        sweep = {f'{c}_gain_{round(100*a)}': ds.label.copy()
                 for c in runner.pilot.CONDITIONS for a in runner.GAINS}
        sweep.update(labels=ds.label, source=ds.indices)
        self.assertEqual(runner.sweep_rows(sweep, ds)[-2]['gain_25'], 100)
        sweep['gauss_05_gain_25'][1] = -1
        with self.assertRaises(ValueError):
            runner.sweep_rows(sweep, ds)
