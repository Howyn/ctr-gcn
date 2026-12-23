import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from model.st_gcn_joint import Model
from model.agcn_joint import Model as AGCN
from tools.run_frame300_baseline import configured_model
from tools import run_frame300_stgcn as runner
from tools.check_mamba import run_backward_check
from tools.run_frame300_parallel30 import read_csv


class MatchedSTGCN(unittest.TestCase):
    @unittest.skipUnless(os.getenv('STGCN_REFERENCE'), 'Set STGCN_REFERENCE to the ST-GCN checkout')
    def test_reference(self):
        # Howyn/ST-GCN afdeda1, net/st_gcn.py, NTU spatial partition.
        with patch.object(sys, 'path', [os.environ['STGCN_REFERENCE'], *sys.path]):
            from net.st_gcn import Model as Reference
        for classes in (60, 120):
            torch.manual_seed(1)
            ref = Reference(9, classes, dict(layout='ntu-rgb+d', strategy='spatial'), True, dropout=.5).eval()
            torch.manual_seed(1)
            model = Model(classes, 9).eval()
            torch.testing.assert_close(ref.A, model.adjacency)
            for a, b in zip(ref.parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(a, b)
            with torch.no_grad():
                x = torch.randn(2, 9, 300, 25, 2)
                torch.testing.assert_close(ref(x), model(x), atol=1e-6, rtol=1e-5)

    def test_update(self):
        model = Model(60, 9)
        run_backward_check(model, torch.optim.SGD(model.parameters(), lr=.01),
                           torch.amp.GradScaler('cuda', enabled=False),
                           torch.randn(2, 9, 32, 25, 2), torch.tensor([0, 1]), False,
                           required_steps=1, checked_parameter='classifier.weight')

    def test_protocol_and_tables(self):
        for variant in runner.OUTPUTS:
            with self.subTest(variant=variant):
                self.check_tables(variant)

    @unittest.skipUnless(os.getenv('AGCN_REFERENCE'), 'Set AGCN_REFERENCE to the 2s-AGCN checkout')
    def test_agcn_reference(self):
        path = Path(os.environ['AGCN_REFERENCE']) / 'model' / 'agcn.py'
        # Original forward unconditionally calls CUDA. Substitute only the device transfer.
        source = path.read_text(encoding='utf-8').replace('self.A.cuda(x.get_device())', 'self.A.to(x.device)')
        for channels, classes in [(3, 60), (9, 60), (9, 120)]:
            namespace = {}
            adapted = source.replace('TCN_GCN_unit(3, 64', 'TCN_GCN_unit(in_channels, 64')
            exec(compile(source if channels == 3 else adapted, str(path), 'exec'), namespace)
            args = dict(graph='graph.ntu_rgb_d.Graph', in_channels=channels, num_class=classes)
            torch.manual_seed(1)
            ref = namespace['Model'](**args).eval()
            torch.manual_seed(1)
            model = AGCN(**args).eval()
            torch.testing.assert_close(model.state_dict(), ref.state_dict())
            with torch.no_grad():
                x = torch.randn(1, channels, 300, 25, 2)
                torch.testing.assert_close(model(x), ref(x))

    def test_agcn_update(self):
        for job in runner.experiments(0):
            config = runner.configuration(job, 'agcn_j')
            model = configured_model(config)
            self.assertIsInstance(model, AGCN)
            self.assertEqual(model.fc.out_features, 120 if job.ntu120_xset else 60)
            run_backward_check(model, torch.optim.SGD(model.parameters(), lr=.01),
                               torch.amp.GradScaler('cuda', enabled=False),
                               torch.randn(2, 9, 32, 25, 2), torch.tensor([0, 1]), False,
                               required_steps=1, checked_parameter='fc.weight')

    def check_tables(self, variant):
        for job in runner.experiments(0):
            with tempfile.TemporaryDirectory() as tmp:
                job.out = Path(tmp) / 'frame300_parallel30'
                job.out.mkdir()
                job.data = Path(tmp) / 'data'
                job.data.write_bytes(b'example')
                windows = job.out / 'windows.npz'
                windows.write_bytes(b'windows')
                sha = runner.digest(windows)
                config = runner.configuration(job, variant)
                original = runner.backbone_config(job, 'ctrgcn')
                self.assertEqual(config['model_args']['num_class'], 120 if job.ntu120_xset else 60)
                for k in original.keys() - {'model', 'model_args', 'work_dir'}:
                    self.assertEqual(original[k], config[k])
                meta = dict(split=job.split_name, mask_policy='all_copies', frame_counts=runner.FRAME_COUNTS,
                            mask_seed=2026, source_windows_sha256=sha, artifacts={'windows.npz': sha}, backbones={})
                for name in ('ctrgcn', 'parallel_mamba'):
                    launch = job.out / name / 'train' / 'launch.yaml'
                    launch.parent.mkdir(parents=True)
                    launch.write_text(yaml.safe_dump(runner.backbone_config(job, name)), encoding='utf-8')
                    meta['backbones'][name] = dict(epoch=30, samples=job.split_sizes['test'],
                        launch_config_sha256=runner.digest(launch), data_sha256=runner.digest(job.data),
                        source_windows_sha256=sha)
                runner.json_write(job.out / 'suite.json', meta)
                source = runner.check_source(job)
                scores = {f'frames_{n}': 90-n for n in runner.FRAME_COUNTS}
                report = dict(samples=job.split_sizes['test'], split=job.split_name+' test',
                              source_windows_sha256=sha, scores=dict(scores, model=variant+'_zero'))
                with patch.object(runner, 'train', return_value={'checkpoint': 'fake'}), \
                     patch.object(runner, 'evaluate') as evaluate, \
                     patch.object(runner, 'verify_all_copies_report', return_value=report), \
                     patch.object(runner, 'checked_test', return_value=(None, None)), \
                     patch.object(runner, 'load_evaluation_model', return_value=(Model(), None)), \
                     patch.object(runner, 'interp_scores', return_value={str(n):90-n/2 for n in runner.FRAME_COUNTS}):
                    runner.run_split(job, source, 'test', variant)
                    self.assertTrue(evaluate.call_args.kwargs['mask_all_copies'])
                    self.assertEqual(evaluate.call_args.kwargs['reference_windows'], windows)
                rows = read_csv(Path(tmp) / runner.OUTPUTS[variant] / 'summary.csv')
                self.assertEqual({r['model']: float(r['occluded_mean']) for r in rows},
                                 {variant+'_zero': 60, variant+'_interp': 75})
                windows.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    runner.check_source(job)
