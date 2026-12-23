"""CPU checks of the residual experiment with real occlusion masks and small synthetic clips."""

from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import yaml

from tools import run_frame300_multiscale as ms


class Clips:
    def __init__(self, split):
        self.split = split
        self.label = np.arange(12) % 3
        self.sample_name = [f'{split}_{i}' for i in range(len(self))]

    def __len__(self):
        return len(self.label)

    def raw_sample(self, index):
        data = np.zeros((3, 300, 25, 2), dtype=np.float32)
        length = 22 + 5 * index
        data[:, :length, :, 0] = np.random.default_rng(index).normal(size=(3, length, 25))
        return data


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_point, self.num_class = 25, 120
        self.temporal_branch = nn.Linear(1, 1)

    def forward(self, data):
        scores = data.new_zeros(len(data), 120)
        scores[:, 0] = 1.
        return scores


class MultiscaleTests(unittest.TestCase):
    def test_single_scale_budget_and_resume(self):
        from tools import run_frame300_mvsa_budget as budget
        for classes in (60, 120):
            single = budget.SingleScaleEvidence(classes)
            multi = ms.MultiscaleEvidence(classes)
            self.assertEqual(budget.size(single) - budget.size(multi), 174)
            self.assertEqual(single.classifier.weight.shape, multi.classifier.weight.shape)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            job = list(ms.experiments(0))[1]
            job.out = Path(tmp)
            job.split_sizes = dict(train=12, test=12)
            config = ms.backbone_config(job, 'parallel_mamba')
            config.update(amp=False, num_worker=0)
            frozen = (Frozen(), nn.Identity(), ms.VisibleEvidence(25, 120))
            for module in (*frozen, multi):
                module.eval().requires_grad_(False)
            receipt = dict(sha256='ref', settings=dict(base_vsm_sha256='base', source={}))
            refs = {key: {f'frames_{n}': 100/3 for n in ms.FRAME_COUNTS}
                    for key in ('forward_gfc', 'forward_gfc_base_vsm', 'forward_gfc_final_vsm')}
            stack.enter_context(patch.object(budget, 'archived', return_value=(
                config, torch.device('cpu'), frozen, multi, receipt, refs)))
            stack.enter_context(patch.object(ms, 'configured_feeder', side_effect=lambda c, s: Clips(s)))
            stack.enter_context(patch.object(ms, 'repair_logits', side_effect=lambda m, r, x, gap: m(x)))
            windows = {n: ms.window_starts(12, n, 2026) for n in ms.FRAME_COUNTS}
            stack.enter_context(patch.object(budget.fw, 'checked_test', return_value=(Clips('test'), windows)))
            budget.compare(job)
            with patch.object(ms, 'fit', side_effect=AssertionError('unexpected retraining')):
                budget.compare(job)
            out = job.out / budget.NAME
            rows = ms.read_csv(out / 'summary.csv')
            self.assertEqual([r['model'] for r in rows], ['mrc', 'single', 'mvsa'])
            self.assertEqual(len(ms.read_csv(out / 'comparison.csv')), 6)
            self.assertEqual(len({r['frames_0'] for r in rows}), 1)

    def test_visible_only_and_empty(self):
        torch.manual_seed(5)
        module = ms.MultiscaleEvidence(60, width=4)
        x = torch.randn(2, 9, 24, 25, 2)
        mask = torch.zeros(2, 2, 24, dtype=torch.bool)
        mask[0, 0, 2:9] = True
        mask[0, 0, 18:] = True
        self.assertFalse(module(x, mask).any())
        nn.init.normal_(module.classifier.weight)
        scores = module(x, mask)
        altered = x.masked_fill(~mask.transpose(1, 2)[:, None, :, None], 1e4)
        torch.testing.assert_close(module(altered, mask), scores)
        self.assertFalse(scores[1].any())
        scores.sum().backward()
        for conv in module.filters:
            self.assertTrue(torch.isfinite(conv.weight.grad).all() and conv.weight.grad.any())

    def test_pairs_exclude_test_and_inactive_samples(self):
        with self.assertRaises(ValueError):
            ms.ActivePairs(Clips('test'), 1, 1)
        pairs = list(ms.ActivePairs(Clips('train'), 1, 1))
        self.assertTrue(pairs)
        self.assertTrue(all(gate > 0 and observed.any() for _, _, _, observed, gate, _ in pairs))

    def test_full_training_paired_replay_and_cached_results(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            job = list(ms.experiments(0))[1]
            job.out = root = Path(tmp)
            job.data = root / 'archive'
            job.data.write_bytes(b'synthetic')
            job.split_sizes = dict(train=12, test=12)
            config = ms.backbone_config(job, 'parallel_mamba')
            config.update(amp=False, num_worker=0)
            stack.enter_context(patch.object(ms, 'backbone_config', return_value=config))
            stage = root / 'parallel_mamba/train'
            stage.mkdir(parents=True)
            launch = stage / 'launch.yaml'
            launch.write_text(yaml.safe_dump(config), encoding='utf-8')
            checkpoint = stage / 'runs-30-1.pt'
            checkpoint.write_bytes(b'backbone')
            saved = dict(epoch=30, checkpoint=str(checkpoint), checkpoint_sha256=ms.digest(checkpoint),
                         launch_config_sha256=ms.digest(launch), data_sha256=ms.digest(job.data))
            model = Frozen()
            stack.enter_context(patch.object(ms, 'load_evaluation_model', return_value=(model, torch.device('cpu'))))
            stack.enter_context(patch.object(ms, 'configured_feeder', side_effect=lambda c, split: Clips(split)))
            stack.enter_context(patch.object(ms, 'BidirectionalGapRepair', side_effect=lambda _: nn.Linear(1, 1)))
            stack.enter_context(patch.object(ms, 'repair_logits', side_effect=lambda m, r, x, gap: m(x)))
            suite = dict(split=job.split_name, mask_policy='all_copies', mask_seed=2026, frame_counts=ms.FRAME_COUNTS,
                         backbones=dict(parallel_mamba=saved))
            for name, branch in [('gap_repair', nn.Linear(1, 1)), ('visible_evidence', ms.VisibleEvidence(25, 120))]:
                (root / name).mkdir()
                path = root / name / 'weights.pt'
                torch.save(branch.state_dict(), path)
                suite[name] = dict(sha256=ms.digest(path), settings=dict(backbone=saved))
            suite['visible_evidence']['settings']['gap_repair_sha256'] = suite['gap_repair']['sha256']
            rep = root / 'visible_evidence_replication'
            rep.mkdir()
            for folder, seeds, frames in [(root, [2026], ms.FRAME_COUNTS), (rep, [2027, 2028], ms.FRAME_COUNTS[1:])]:
                windows, rows = {}, []
                for seed in seeds:
                    for n in frames:
                        windows[f'frames_{n}_seed_{seed}'] = ms.window_starts(12, n, seed)
                        rows.append(dict(frames=n, mask_seed=seed, **{ms.MODELS[1]: 100/3}))
                np.savez(folder / 'windows.npz', samples=Clips('test').sample_name, **windows)
                ms.write_csv(folder / 'comparison.csv', rows)
                artifacts = {p: ms.digest(folder / p) for p in ['windows.npz', 'comparison.csv']}
                if folder == root:
                    ms.json_write(root / 'suite.json', dict(suite, artifacts=artifacts))
                else:
                    ms.json_write(rep / 'metadata.json', dict(source=suite, artifacts=artifacts))
            ms.run(job, False)
            self.assertFalse(any(p.requires_grad or p.grad is not None for p in model.parameters()))
            with patch.object(ms, 'fit', side_effect=AssertionError('unnecessary retraining')):
                ms.run(job, True)
                with patch.object(ms, 'evaluate', side_effect=AssertionError('unnecessary evaluation')):
                    ms.run(job, False)
            for seed in ms.MASK_SEEDS:
                out = root / f'multiscale_v1/seed{seed}'
                rows = ms.read_csv(out / 'comparison.csv')
                self.assertEqual(len(rows), 6 if seed == 2026 else 5)
                if seed == 2026:
                    self.assertEqual(rows[0]['old_top1'], rows[0]['new_top1'])
                self.assertEqual(len(ms.read_csv(out / 'summary.csv')), 3)
            v1 = root / 'multiscale_v1'
            v1_hash = ms.digest(v1 / 'weights.pt')
            ms.run(job, False, upgrade=True)
            v2 = root / 'multiscale_v2'
            self.assertEqual(ms.digest(v1 / 'weights.pt'), v1_hash)
            self.assertNotEqual(ms.digest(v2 / 'weights.pt'), v1_hash)
            old_rows = ms.read_csv(v1 / 'seed2026/comparison.csv')
            new_rows = ms.read_csv(v2 / 'seed2026/comparison.csv')
            self.assertEqual([r['new_top1'] for r in old_rows], [r['prior_top1'] for r in new_rows])
            self.assertEqual(new_rows[0]['vs_v1_pp'], '0.0')
            self.assertEqual(len(ms.read_csv(v2 / 'seed2026/summary.csv')), 4)
            with patch.object(ms, 'fit', side_effect=AssertionError('unnecessary retraining')):
                ms.run(job, False, upgrade=True)
            ms.run(job, False, upgrade=True, continuation_seed=2)
            seed2 = root / 'multiscale_v2_train2/seed2026'
            self.assertEqual([r['train_seed'] for r in ms.read_csv(seed2 / 'summary.csv')], ['1', '1', '1', '2'])
            self.assertEqual(ms.digest(v1 / 'weights.pt'), v1_hash)
            checkpoint.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed input'):
                ms.run(job, False)
