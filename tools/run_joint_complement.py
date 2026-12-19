"""NTU60 pilot: train a matched masking control and a fixed-scan complementary model."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_complement import AUX_WEIGHT, GROUPS, Complement
from model.joint_visible import Matched
from tools import run_joint_visible_probe as probe
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown

exp, pilot = probe.exp, probe.pilot
OUT = exp.OUT.with_name('joint_complement_pilot8')
NEW = {'matched': Matched, 'complement': Complement}
MODES = ('standard', 'matched', 'fixed', 'complement')
PAIRS = (('matched', 'standard'), ('fixed', 'matched'), ('fixed', 'standard'),
         ('complement', 'fixed'), ('complement', 'matched'), ('complement', 'standard'))


class Objective:
    def __init__(self):
        self.steps = []

    def __call__(self, model, x, labels):
        logits, main, aux, chosen = model.training_losses(x, labels)
        counts = torch.nn.functional.one_hot(chosen + 1, len(GROUPS)+1).sum(0)
        self.steps.append(torch.cat((torch.stack((main.detach(), aux.detach())), counts.float())))
        return logits, main + AUX_WEIGHT * aux

    def epoch_metrics(self):
        values = torch.stack(self.steps).cpu()
        self.steps.clear()
        totals = values[:, 2:].sum(0).long().tolist()
        active = sum(totals[1:])
        if not active:
            raise RuntimeError('No eligible auxiliary examples throughout the epoch.')
        print(f'  Complement active {active}/{sum(totals)}, skipped {totals[0]}.')
        return dict(main_ce=values[:, 0].mean().item(), aux_ce_batch_mean=values[:, 1].mean().item(),
                    skipped=totals[0], **dict(zip(GROUPS, totals[1:])))


def preflight(device, batch):
    # Test the largest computation graph (two passes through the shared tail).
    pilot.reset()
    model = Complement().to(device).train()
    x = torch.randn(batch, 3, 64, 25, 2, device=device) * .1
    x[0, :, :, :, 1] = 0
    labels = torch.arange(batch, device=device) % 60
    with torch.autocast('cuda', dtype=torch.bfloat16):
        _, main, aux, choice = model.training_losses(x, labels)
        loss = main + AUX_WEIGHT * aux
    if not torch.isfinite(loss) or not (choice >= 0).any() or not aux.requires_grad:
        raise RuntimeError('Invalid auxiliary training loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    for m in [model.spatial_mamba, *(b.mamba for b in model.blocks)]:
        grad = m.in_proj.weight.grad
        if grad is None or not grad.count_nonzero():
            raise RuntimeError('Missing Mamba gradient.')
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            if not m.track_running_stats or m.num_batches_tracked.item() != 1:
                raise RuntimeError('Auxiliary forward updated BN statistics.')
    print(f'BF16 joint loss, backward and BN checks passed at batch {batch}.')


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable. Check nvidia-smi and start AutoDL in GPU mode.')
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expected BF16 support.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if args.shutdown:
        check_shutdown_command(pilot.SHUTDOWN)
    print('Checking NTU60, standard and spatial Mamba pilot archives.')
    controls, old, receipt = probe.load_models(args.data, device)
    batch = old['batch']
    config = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                 text=True).strip(),
                  pilot=old, visible_sha256=receipt['sha256']['visible.pt'],
                  predictions_sha256=receipt['sha256']['predictions.npz'], batch=batch,
                  lr=list(pilot.LR), train_seed=pilot.TRAIN_SEED, optimizer='AdamW',
                  weight_decay=.01, aux_weight=AUX_WEIGHT, training_parts=GROUPS,
                  raw_occlusion_training=False, scan='fixed', bootstrap=probe.study.REPEATS)
    path = OUT/'settings.json'
    if any(OUT.iterdir()) and (not path.is_file() or json.loads(path.read_text()) != config):
        raise ValueError('Output folder belongs to a different configuration.')
    preflight(device, batch)
    train, val = pilot.split_data(args.data)
    if (len(val) != receipt['validation_samples'] or np.intersect1d(train.indices, val.indices).size
            or len(train)+len(val) != 40091):
        raise ValueError('Pilot split mismatch.')
    with np.load(exp.OUT/'predictions.npz') as prev:
        if not (np.array_equal(val.indices, prev['source']) and np.array_equal(val.label, prev['labels'])
                and np.array_equal(prev['conditions'], list(exp.PARTS))):
            raise ValueError('Changed validation data or condition order.')
        saved = {m: prev[m] for m in ('standard', 'fixed')}
    pilot.write_json(path, config)
    pred, costs, changes = {}, [], {}

    def evaluate(model, mode):
        print(f'Evaluating {mode} over {len(val)} clips, six conditions.')
        results, audit, cost = exp.evaluate(model, (mode,), val, device, batch)
        if audit != receipt['visibility']:
            raise ValueError('Unexpected visibility statistics.')
        pred.update(results)
        costs.extend(cost)
        if mode in saved:
            if saved[mode].shape != pred[mode].shape:
                raise ValueError('Prediction shape mismatch.')
            counts = (saved[mode] != pred[mode]).sum(axis=1)
            changes[mode] = counts.tolist()
            if counts.max() > .01*len(val):
                raise ValueError(f'Baseline replay discrepancy >1%: {changes}')
        scores = 100 * (pred[mode] == val.label).mean(axis=1)
        print(f'{mode}: clean {scores[0]:.3f}%, five parts {scores[1:].mean():.3f}%')

    evaluate(controls.base, 'standard')
    evaluate(controls.full, 'fixed')
    print('Archived prediction changes by condition:', changes)
    del controls
    for arm, cls in NEW.items():
        model = pilot.fit(arm, train, config, OUT, device, cls,
                          objective=Objective() if arm == 'complement' else None)
        exp.verify_training(model, config, OUT, arm)
        evaluate(model, arm)
        del model
    with (OUT/'complement_epochs.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            active = sum(int(row[name]) for name in GROUPS)
            if active <= 0 or active + int(row['skipped']) != len(train)//batch*batch:
                raise ValueError('Incomplete auxiliary selection history.')
    summary, paired = probe.report(pred, val.label, modes=MODES, contrasts=PAIRS, shuffles=None)
    arrays = dict(source=val.indices, labels=val.label, conditions=np.array(list(exp.PARTS)), **pred)
    np.savez_compressed(OUT/'predictions.npz', **arrays)
    with np.load(OUT/'predictions.npz') as saved_arrays:
        if any(not np.array_equal(saved_arrays[k], v) for k, v in arrays.items()):
            raise ValueError('Prediction readback failed.')
    files = ['settings.json', 'predictions.npz']
    for arm in NEW:
        files.extend([arm+'.pt', arm+'_epochs.csv'])
    hashes = {f: digest(OUT/f) for f in files}
    for name, rows in [('summary.csv', summary), ('paired.csv', paired), ('cost.csv', costs)]:
        hashes[name] = probe.study.v3.save_checked(OUT/name, rows)
    proof = dict(sha256=hashes, validation_samples=len(val), replay_changes=changes)
    pilot.write_json(OUT/'verified.json', proof)
    if json.loads((OUT/'verified.json').read_text()) != proof:
        raise ValueError('Receipt readback failed.')
    print((OUT/'summary.csv').read_text())
    for row in paired:
        if row['condition'] == 'part_mean':
            print(f"{row['contrast']}: {row['delta_pp']:+.3f} pp "
                  f"[{row['lower95_pp']:+.3f}, {row['upper95_pp']:+.3f}]")
    print(f'Results verified: {OUT}')
    if args.shutdown:
        os.sync()
        print('Requesting AutoDL shutdown.')
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is active.')
        if (OUT/'verified.json').exists():
            parser.error('Already complete. See summary.csv.')
        run(args)


if __name__ == '__main__':
    main()
