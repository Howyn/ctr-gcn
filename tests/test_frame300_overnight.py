import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import run_frame300_overnight as queue


class Overnight(unittest.TestCase):
    def test_queue(self):
        for failure in ('none', 'process', 'corrupt'):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp, \
                    patch.object(queue, 'ROOT', Path(tmp)), patch.object(queue, 'log'), \
                    patch.object(queue, 'check_shutdown_command'), patch.object(queue, 'request_shutdown') as stop, \
                    patch.object(queue.os, 'sync', create=True), patch.object(queue.subprocess, 'run') as launch:
                calls = []

                def simulate(cmd, **kwargs):
                    self.assertNotIn('--shutdown', cmd)
                    model = cmd[cmd.index('--model')+1] if '--model' in cmd else 'mvsa'
                    dataset = cmd[cmd.index('--dataset')+1]
                    calls.append((model, dataset))
                    if failure == 'process' and len(calls) == 2:
                        raise queue.subprocess.CalledProcessError(1, cmd)
                    folder = Path(tmp) / 'work_dir' / queue.SPLITS[dataset] / queue.FOLDERS[model]
                    folder.mkdir(parents=True)
                    names = ['single', 'mvsa', 'mrc'] if model == 'mvsa' else [model+'_interp', model+'_zero']
                    detail = folder / ('comparison.csv' if model == 'mvsa' else 'per_mask.csv')
                    detail.write_text('example')
                    summary = folder / 'summary.csv'
                    with summary.open('w', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['model', 'train_seed', *queue.FIELDS, 'occluded_mean'])
                        for name in names:
                            writer.writerow([name, 1, 90, 80, 70, 60, 50, 40, 60])
                    hashes = {p.name: queue.digest(p) for p in (summary, detail)}
                    (folder / 'verified.json').write_text(json.dumps(dict(sha256=hashes)))
                    if failure == 'corrupt' and len(calls) == 2:
                        detail.write_text('changed')

                launch.side_effect = simulate
                if failure == 'none':
                    queue.run(0, True)
                    stop.assert_called_once_with(queue.SHUTDOWN)
                    table = Path(tmp) / 'work_dir' / 'frame300_overnight.csv'
                    self.assertEqual(len(table.read_text().splitlines()), 15)
                else:
                    with self.assertRaises(RuntimeError):
                        queue.run(0, True)
                    stop.assert_not_called()
                self.assertEqual(calls, [(m, ds) for m in queue.FOLDERS for ds in queue.SPLITS])
