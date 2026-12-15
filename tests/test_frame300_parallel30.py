"""Exercise both datasets, the real report writers and the shutdown gate on CPU."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tools import run_frame300_baseline as baseline
from tools import run_frame300_parallel15 as suite
from tools import run_frame300_parallel30 as queue
from tools import run_frame300_visible_evidence_replication as replication


class TinySplit:
    def __init__(self, split):
        self.split = split
        self.sample_name = [split + str(i) for i in range(2)]

    def __len__(self):
        return len(self.sample_name)


def mock_training(command, **kwargs):
    if '--config' in command:
        work = Path(command[-1]).parent
        for epoch in (24, 26, 28, 30):
            (work / f'runs-{epoch}-100.pt').write_bytes(str(epoch).encode())


def mock_pair(model, repair, auxiliary, dataset, config, device):
    fixed = int(dataset.count > 0)
    return dict(samples=2, auxiliary_active_samples=fixed, active_without_interpolation=0,
                bidirectional_repair=50., bidirectional_repair_visible_evidence=50. + 50. * fixed,
                delta_pp=50. * fixed, fixed=fixed, broken=0, delta_without_interpolation_pp='')


class Parallel30Tests(unittest.TestCase):
    def test_two_complete_reports_before_shutdown_and_corruption_blocks_shutdown(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            def mock(*args, **kwargs):
                return stack.enter_context(patch.object(*args, **kwargs))

            mock(queue, 'ROOT', Path(temp))
            jobs = list(queue.experiments(0))
            for job in jobs:
                job.data.parent.mkdir(parents=True)
                job.data.write_bytes(b'data')
                job.split_sizes = {'train': 2, 'test': 2}
            mock(queue, 'experiments', return_value=jobs)
            mock(queue, 'check_archive')
            mock(queue, 'check_shutdown_command')
            shutdown = mock(queue, 'request_shutdown')
            mock(queue.os, 'sync', create=True)
            mock(queue.subprocess, 'check_output', return_value='commit')
            mock(queue.subprocess, 'run', side_effect=mock_training)
            mock(torch.cuda, 'get_device_name', return_value='mock')
            mock(torch.cuda, 'empty_cache')
            mock(suite, 'configured_feeder', side_effect=lambda config, split: TinySplit(split))
            mock(baseline, 'load_evaluation', return_value=(None, TinySplit('test'), 'cpu'))
            mock(baseline, 'evaluate_top1', return_value=50.)
            mock(suite, 'evaluate_top1', return_value=50.)
            model = torch.nn.Module()
            model.temporal_branch = torch.nn.Linear(1, 1)
            model.num_point, model.num_class = 25, 60
            mock(suite, 'load_evaluation_model', return_value=(model, 'cpu'))
            mock(suite, 'BidirectionalGapRepair', return_value=torch.nn.Linear(1, 1))
            train_repair = mock(suite, 'train_repair')
            train_aux = mock(suite, 'train_auxiliary')
            mock(suite, 'evaluate_auxiliary', side_effect=mock_pair)
            mock(replication, 'evaluate', side_effect=mock_pair)

            queue.run(0, True)
            shutdown.assert_called_once_with(queue.SHUTDOWN)
            self.assertEqual((train_repair.call_count, train_aux.call_count), (2, 2))
            receipt = json.loads((Path(temp) / 'work_dir/frame300_parallel30_completed.json').read_text())
            self.assertEqual([r['split'] for r in receipt['runs']], ['NTU60 X-Sub', 'NTU120 X-Set'])
            for report in receipt['runs']:
                self.assertEqual(len(report['checkpoints']), 8)
            shutdown.reset_mock()
            (jobs[1].out / 'summary.csv').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed result'):
                queue.run(0, True)
            shutdown.assert_not_called()
