import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from test_joint_asu_pilot import stubs
from tools import run_joint_asu_formal as job
from tools.joint_asu_cost import contractions


class FormalTests(unittest.TestCase):
    def test_schedule_and_conditions(self):
        self.assertEqual(job.RATES[:2], [.0005, .001])
        self.assertEqual(len(job.RATES), 15)
        self.assertAlmostEqual(job.RATES[-1], 1e-5)
        self.assertTrue(all(a > b for a, b in zip(job.RATES[1:], job.RATES[2:])))
        self.assertEqual(len(job.SPLITS), 2)
        for split in job.SPLITS:
            cfg = job.configuration(split, 'rev', 'sum')
            self.assertEqual((cfg['train_seed'], cfg['noise_seed']), (1, 2026))
            self.assertEqual(len(cfg['arms']), 4)
            self.assertEqual(len(cfg['variants']), 6)
            self.assertEqual(len(cfg['conditions']), 9)

    def test_official_xset_raw_xyz_not_repeated_features(self):
        names = np.array(['S002', 'S001', 'S004', 'S003'])
        labels = np.array([59, 1, 119, 3])
        source = (np.array([0,1]), np.array([2,3]))
        target = (np.array([0,2]), np.array([1,3]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'toy.npz'
            with ZipFile(path, 'w') as archive:
                for part, ids in zip(('train', 'test'), source):
                    xyz = np.zeros((2,300,150), dtype='<f4')
                    xyz[:, :80, :75] = ids[:, None, None] + 1
                    for key, array in [('x',xyz), ('y',np.eye(120)[labels[ids]])]:
                        with archive.open(f'{key}_{part}.npy','w') as f:
                            np.save(f, array)
            plan = names, labels, source, target, np.arange(4)
            with patch.object(job.xset, 'split_indices', return_value=plan):
                for split, ids in zip(('train','test'), target):
                    ds = job.XSetClips(path, split=split, window_size=64, p_interval=[.95])
                    np.testing.assert_array_equal(ds.indices, ids)
                    for i, idx in enumerate(ids):
                        x, y, row = ds[i]
                        self.assertEqual((y,row), (labels[idx],i))
                        self.assertEqual(x.shape, (3,64,25,2))
                        np.testing.assert_allclose(x[...,0], idx+1)
                        self.assertFalse(x[...,1].any())
                    del ds

    def test_class_heads_cost_and_statistics(self):
        with stubs(), torch.no_grad():
            x = torch.randn(1,3,64,25,2)
            costs = {}
            for arm, cls in job.ARMS.items():
                model = cls(num_class=120).eval()
                self.assertEqual(model(x, arm).shape, (1,120))
                costs[arm] = contractions(model, arm, x)['major_macs']
            self.assertGreater(costs['single'], costs['features'])
        labels = np.array([119, 0, 16])
        pred = {f'{c}_{k}':labels.copy() for c in job.pilot.CONDITIONS for k in job.VARIANTS}
        for c in job.study.GROUPS['gauss_mean']:
            pred[c+'_feature_trained'][0] = 0
        hits = job.study.correct(pred, labels, job.VARIANTS, classes=120)
        summary, paired = job.study.report(hits, 2026)
        self.assertNotIn('multiscale', summary[0])
        row = next(r for r in summary if r['condition']=='gauss_mean')
        self.assertAlmostEqual(row['motion_after_feature_pp'], 100/3, places=4)
        self.assertTrue(any(p['contrast']=='combined_vs_median' for p in paired))

    def test_resume_uses_saved_optimizer_and_epoch_shuffle(self):
        class Net(nn.Linear):
            def __init__(self):
                super().__init__(3, 2)
            def forward(self, x, mode):
                return super().forward(x)
        def loader(ds, **kw):
            kw.update(num_workers=0, pin_memory=False)
            return DataLoader(ds, **kw)
        ds = TensorDataset(torch.randn(12,3), torch.arange(12)%2, torch.arange(12))
        settings = dict(lr=[.001,.0005], batch=4)
        def train(folder):
            return job.pilot.fit('single', ds, settings, folder, 'cpu', Net, resumable=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(job.pilot, 'DataLoader', loader), \
                patch.object(torch, 'autocast', return_value=contextlib.nullcontext()), \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)
            expected = train(path)
            other = path/'partial'
            other.mkdir()
            save = torch.save
            def interrupt(obj, filename):
                if obj.get('history') and len(obj['history']) == 2:
                    raise InterruptedError()
                save(obj, filename)
            with patch.object(torch, 'save', side_effect=interrupt), self.assertRaises(InterruptedError):
                train(other)
            actual = train(other)
            torch.testing.assert_close(expected.state_dict(), actual.state_dict(), rtol=0, atol=0)
            self.assertEqual(len((other/'single_epochs.csv').read_text().splitlines()), 3)
