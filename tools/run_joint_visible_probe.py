"""Inference-only controls for the NTU60 visible-joint development experiment."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_asu import Model as Backbone
from model.joint_visible import Model, observed, tree_order
from tools import run_joint_visible as exp
from tools.autodl_shutdown import digest

pilot, study = exp.pilot, exp.study
OUT = exp.OUT.with_name('joint_visible_probe8')
SHUFFLES = {f'random_{s}': np.random.default_rng(s).permutation(25).tolist()
            for s in (2026, 2027, 2028)}
MODES = ('standard', 'empty_only', 'mask_only', 'no_space', 'fixed', 'visible', *SHUFFLES)
CONTRASTS = (('visible', 'standard'), ('empty_only', 'standard'),
             ('mask_only', 'empty_only'), ('mask_only', 'standard'),
             ('visible', 'mask_only'), ('visible', 'no_space'),
             ('visible', 'random_mean'), ('visible', 'fixed'))


def masked_temporal(model, x, empty_only=False):
    """Use the original temporal path with B's two masks, bypassing spatial Mamba."""
    if model.training:
        raise ValueError('Evaluation mode required.')
    seen = observed(x)
    if empty_only:
        seen = seen.any(1, keepdim=True)
    keep = seen[:, None, None, :]

    def suppress(module, inputs, output):
        return output * keep

    middle = model.blocks[1]
    # Before the temporal residual and after the block. Remove even on error.
    with ExitStack() as stack:
        stack.enter_context(middle.spatial.register_forward_hook(suppress))
        stack.enter_context(middle.register_forward_hook(suppress))
        return Backbone.forward(model, x, 'standard')


class Interventions:
    def __init__(self, base, full):
        self.base, self.full = base, full
        self.orders = {key: full.order.new_tensor(order) for key, order in SHUFFLES.items()}

    def __call__(self, x, mode):
        if mode == 'standard':
            return self.base(x, 'standard')
        if mode in ('empty_only', 'mask_only'):
            return masked_temporal(self.base, x, empty_only=mode == 'empty_only')
        if mode == 'no_space':
            return masked_temporal(self.full, x)
        if mode in self.orders:
            # Replace only the DFS buffer, never relabel the input or graph.
            return torch.func.functional_call(self.full, {'order': self.orders[mode]},
                                              (x, 'visible'))
        return self.full(x, mode)


def report(pred, labels, *, modes=MODES, contrasts=CONTRASTS, shuffles=SHUFFLES, classes=60):
    parts = list(exp.PARTS)
    hits = {}
    for mode in modes:
        p = pred[mode]
        if (p.shape != (len(parts), len(labels)) or p.dtype.kind not in 'iu'
                or (p < 0).any() or (p >= classes).any()):
            raise ValueError(f'Invalid predictions: {mode}')
        correct = (p == labels).astype(float)
        others = [i for i, part in enumerate(parts) if part not in ('hands', 'clean')]
        hits[mode] = np.vstack([correct, correct[1:].mean(0), correct[others].mean(0)])
    # Average accuracies per clip, not logits. Orders are not extra samples.
    if shuffles:
        hits['random_mean'] = np.mean([hits[key] for key in shuffles], axis=0)
    conditions = parts + ['part_mean', 'without_hands_mean']
    summary = [dict(condition=name, **{k: round(float(v[j].mean()*100), 5)
                                       for k, v in hits.items()})
               for j, name in enumerate(conditions)]
    differences = np.stack([hits[a] - hits[b] for a, b in contrasts])
    # Distinguish loss of ordinary recognition from additional sensitivity to occlusion.
    adjusted = differences[:, -2:, :] - differences[:, :1, :]
    intervals = study.bootstrap(np.concatenate([differences, adjusted], axis=1))
    names = conditions + ['part_mean_minus_clean', 'without_hands_mean_minus_clean']
    paired = []
    for (a, b), estimates in zip(contrasts, intervals):
        for name, (mean, lo, hi) in zip(names, estimates.round(5).tolist()):
            paired.append(dict(condition=name, contrast=f'{a}_vs_{b}',
                               delta_pp=mean, lower95_pp=lo, upper95_pp=hi))
    return summary, paired


def load_models(data, device):
    cfg, proof = exp.v2.source_info(pilot.OUT, digest(data, show_progress=True), standard_only=True)
    source = exp.OUT
    receipt = json.loads((source/'verified.json').read_text())
    for name in ('settings.json', 'visible.pt', 'predictions.npz', 'visible_epochs.csv'):
        if digest(source/name) != receipt['sha256'][name]:
            raise ValueError(f'Changed visible pilot artifact: {name}')
    settings = json.loads((source/'settings.json').read_text())
    if (settings['source'] != cfg or settings['standard_sha256'] != proof['sha256']['standard.pt']
            or settings['batch'] != cfg['batch'] or settings['parts'] != exp.PARTS
            or settings['order_1_based'] != (tree_order()+1).tolist()
            or settings['train_occlusion'] or settings['lr'] != list(pilot.LR)
            or receipt['validation_samples'] != proof['validation_samples']):
        raise ValueError('Incompatible pilot settings or source weights.')
    base = exp.v2.restore(pilot.OUT, cfg, 'standard', device)
    full = Model()
    saved = torch.load(source/'visible.pt', map_location='cpu', weights_only=True)
    full.load_state_dict(saved['model'], strict=True)
    exp.verify_training(full, settings, source)
    if not torch.equal(full.order, tree_order()):
        raise ValueError('Unexpected trained order.')
    return Interventions(base, full.to(device).eval()), settings, receipt


def run(args):
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    print('Inference only. Checking both 8-epoch archives and the NTU60 development data.')
    probe, settings, receipt = load_models(args.data, device)
    train, val = pilot.split_data(args.data)
    if (len(val) != receipt['validation_samples'] or np.intersect1d(train.indices, val.indices).size
            or len(train)+len(val) != 40091):
        raise ValueError('Pilot split mismatch.')
    del train
    with np.load(exp.OUT/'predictions.npz') as old:
        if not (np.array_equal(old['source'], val.indices) and np.array_equal(old['labels'], val.label)
                and np.array_equal(old['conditions'], list(exp.PARTS))):
            raise ValueError('Validation samples, labels or condition order differ.')
        replay = {k: old[k] for k in exp.MODES}
    config = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                 text=True).strip(),
                  pilot=settings, visible_sha256=receipt['sha256']['visible.pt'],
                  predictions_sha256=receipt['sha256']['predictions.npz'],
                  random_orders_zero_based=SHUFFLES, bootstrap=study.REPEATS,
                  modes=list(MODES), conditions=list(exp.PARTS))
    path = OUT/'settings.json'
    if any(OUT.iterdir()) and (not path.is_file() or json.loads(path.read_text()) != config):
        raise ValueError('Incompatible probe directory.')
    pilot.write_json(path, config)
    print(f'Evaluating {len(MODES)} modes on {len(val)} held-out clips x {len(exp.PARTS)} conditions.')
    pred, audit, _ = exp.evaluate(probe, MODES, val, device, settings['batch'], benchmark=False)
    if audit != receipt['visibility'] or not torch.equal(probe.full.order.cpu(), tree_order()):
        raise ValueError('Visibility or scan order changed.')
    changes = {}
    for mode, previous in replay.items():
        if pred[mode].shape != previous.shape:
            raise ValueError('Archive shape mismatch.')
        counts = (pred[mode] != previous).sum(axis=1)
        changes[mode] = dict(zip(exp.PARTS, counts.tolist()))
        if counts.max() > .01*len(val):
            raise ValueError(f'Pilot predictions changed by >1%: {changes}')
    print('Replay changes per condition:', changes)
    summary, paired = report(pred, val.label)
    arrays = dict(source=val.indices, labels=val.label, conditions=np.array(list(exp.PARTS)), **pred)
    np.savez_compressed(OUT/'predictions.npz', **arrays)
    with np.load(OUT/'predictions.npz') as saved:
        if any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
            raise ValueError('Prediction readback failed.')
    hashes = {f: digest(OUT/f) for f in ('settings.json', 'predictions.npz')}
    for name, rows in [('summary.csv', summary), ('paired.csv', paired)]:
        hashes[name] = study.v3.save_checked(OUT/name, rows)
    pilot.write_json(OUT/'verified.json', dict(sha256=hashes, validation_samples=len(val),
                                              replay_changes=changes))
    print((OUT/'summary.csv').read_text())
    for row in paired:
        if row['condition'] == 'part_mean':
            print(f"{row['contrast']}: {row['delta_pp']:+.3f} pp "
                  f"[{row['lower95_pp']:+.3f}, {row['upper95_pp']:+.3f}]")
    print(f'Validated {OUT}. No shutdown requested.')


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is active.')
        if (OUT/'verified.json').exists():
            parser.error('Already complete. See paired.csv.')
        run(args)


if __name__ == '__main__':
    main()
