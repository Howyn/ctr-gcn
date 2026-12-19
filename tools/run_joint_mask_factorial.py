"""Separate empty-slot and missing-joint masks on two frozen NTU60 pilot networks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_visible import Matched, Model, observed, tree_order
from tools import run_joint_visible as exp
from tools.autodl_shutdown import digest

pilot = exp.pilot
SOURCE = exp.OUT.with_name('joint_complement_pilot8')
OUT = exp.OUT.with_name('joint_mask_factorial8')
ARMS = ('matched', 'fixed')
MODES = ('off', 'empty', 'joint', 'both')


def masks(seen):
    """True means keep. An empty actor is never a partially observed actor."""
    active = seen.any(1, keepdim=True)
    return dict(off=torch.ones_like(seen), empty=active.expand_as(seen),
                joint=seen | ~active, both=seen)


def infer(model, x):
    if model.training:
        raise RuntimeError('Frozen evaluation only.')
    encoded, seen = model.encode(x)
    # All four conditions get identical occluded XYZ and an identical prefix.
    # Neither the clean actor count nor the synthetic mask is a model input.
    return {mode: model.finish(encoded, keep, x.size(-1), compact=False)[0]
            for mode, keep in masks(seen).items()}


def load_models(data, device):
    def checked(root, names):
        receipt = json.loads((root/'verified.json').read_text())
        for name in names:
            if digest(root/name) != receipt['sha256'][name]:
                raise ValueError(f'Changed archive: {root/name}')
        return json.loads((root/'settings.json').read_text()), receipt

    cfg, proof = checked(SOURCE, ['settings.json', 'matched.pt', 'matched_epochs.csv',
                                  'predictions.npz'])
    old, prior = checked(exp.OUT, ['settings.json', 'visible.pt', 'visible_epochs.csv'])
    if (cfg['pilot'] != old or cfg['visible_sha256'] != prior['sha256']['visible.pt']
            or proof['validation_samples'] != prior['validation_samples']
            or cfg['batch'] != old['batch'] or cfg['lr'] != old['lr'] or cfg['lr'] != list(pilot.LR)
            or cfg['train_seed'] != old['train_seed'] or old['parts'] != exp.PARTS
            or old['order_1_based'] != (tree_order()+1).tolist() or cfg['scan'] != 'fixed'
            or old['train_occlusion'] or cfg['raw_occlusion_training']
            or old['source']['data_sha256'] != digest(data, show_progress=True)):
        raise ValueError('Incompatible pilot archives or dataset.')
    models = {}
    for name, net, root, settings, arm in [('matched', Matched(), SOURCE, cfg, 'matched'),
                                            ('fixed', Model(), exp.OUT, old, 'visible')]:
        state = torch.load(root/f'{arm}.pt', map_location='cpu', weights_only=True)
        net.load_state_dict(state['model'], strict=True)
        exp.verify_training(net, settings, root, arm)
        if name == 'fixed' and not torch.equal(net.order, tree_order()):
            raise ValueError('Incorrect fixed scan order.')
        models[name] = net.requires_grad_(False).eval().to(device)
    return models, cfg, proof, prior['visibility']


@torch.inference_mode()
def evaluate(models, val, device, batch):
    output = {f'{a}_{m}': torch.empty(len(exp.PARTS), len(val), dtype=torch.long, device=device)
              for a in ARMS for m in MODES}
    counts = []
    cursor = 0
    missing = np.zeros(25, dtype=np.int64)
    for x, labels, ids in DataLoader(val, batch_size=batch, shuffle=False):
        if not (np.array_equal(ids.numpy(), np.arange(cursor, cursor+len(x)))
                and np.array_equal(labels.numpy(), val.label[ids.numpy()])):
            raise ValueError('Unexpected validation order.')
        x = x.to(device)
        clean_seen = observed(x)
        active = clean_seen.any(1)
        counts.append(active.view(len(x), -1).sum(1).cpu().numpy())
        missing += (active[:, None] & ~clean_seen).sum(0).cpu().numpy()
        for j, part in enumerate(exp.PARTS):
            y = exp.hide(x, part)
            if not torch.equal(observed(y).any(1), active):
                raise ValueError(f'{part} removed a whole actor; factorial split undefined.')
            for arm, model in models.items():
                for mode, logits in infer(model, y).items():
                    if logits.shape != (len(x), 60) or not torch.isfinite(logits).all():
                        raise ValueError(f'Bad logits: {arm}/{mode}/{part}')
                    output[f'{arm}_{mode}'][j, cursor:cursor+len(x)] = logits.argmax(1)
        cursor += len(x)
        if cursor % (batch*20) == 0 or cursor == len(val):
            print(f'  {cursor}/{len(val)} clips, both networks and all conditions')
    if cursor != len(val):
        raise ValueError('Incomplete evaluation.')
    preds = {k: tensor.cpu().numpy() for k, tensor in output.items()}
    return preds, np.concatenate(counts), missing


def check_replay(pred, counts, missing, archived):
    changes = {}
    for arm in ARMS:
        off, empty, joint, both = [pred[f'{arm}_{m}'] for m in MODES]
        two = counts == 2
        if not (np.array_equal(off[:, two], empty[:, two])
                and np.array_equal(joint[:, two], both[:, two])):
            raise ValueError('Empty-slot switch changed a two-actor prediction.')
        if not missing.any() and not (np.array_equal(off[0], joint[0])
                                      and np.array_equal(empty[0], both[0])):
            raise ValueError('Joint switch changed fully observed clean predictions.')
        if both.shape != archived[arm].shape:
            raise ValueError('Archived predictions differ in shape.')
        differences = (both != archived[arm]).sum(1)
        if differences.max() > .01*len(counts):
            raise ValueError(f'{arm}: replay deviation exceeds 1%: {differences}')
        changes[arm] = differences.tolist()
    return changes


def effects(hits):
    contrasts = {}
    for arm in ARMS:
        off, empty, joint, both = [hits[f'{arm}_{m}'] for m in MODES]
        contrasts.update({
            arm+'_empty_vs_standard': empty - hits['standard'],
            arm+'_both_vs_standard': both - hits['standard'],
            arm+'_empty_vs_off': empty - off,
            arm+'_joint_vs_off': joint - off,
            arm+'_both_vs_empty': both - empty,
            arm+'_both_vs_joint': both - joint,
            arm+'_interaction': (both - empty) - (joint - off)})
    contrasts['fixed_vs_matched_empty'] = hits['fixed_empty'] - hits['matched_empty']
    contrasts['fixed_vs_matched_both'] = hits['fixed_both'] - hits['matched_both']
    contrasts['fixed_minus_matched_joint_gain'] = (
        contrasts['fixed_both_vs_empty'] - contrasts['matched_both_vs_empty'])
    return contrasts


def report(pred, labels, counts):
    names = list(exp.PARTS)
    others = [i for i, name in enumerate(names) if name not in ('clean', 'hands')]
    hits = {}
    for key, p in pred.items():
        if (p.shape != (len(names), len(labels)) or p.dtype.kind not in 'iu'
                or (p < 0).any() or (p >= 60).any()):
            raise ValueError(f'Invalid predictions for {key}')
        correct = (p == labels).astype(float)
        hits[key] = np.vstack([correct, correct[1:].mean(0), correct[others].mean(0)])
    names += ['part_mean', 'without_hands_mean']
    summary, paired = [], []
    for group, ids in [('all', counts >= 0), ('one', counts == 1), ('two', counts == 2),
                       ('zero', counts == 0)]:
        n = int(ids.sum())
        if not n:
            continue
        subset = {k: v[:, ids] for k, v in hits.items()}
        for j, name in enumerate(names):
            summary.append(dict(group=group, samples=n, condition=name,
                                **{k: round(100*float(v[j].mean()), 5) for k, v in subset.items()}))
        differences = effects(subset)
        # Clip-level pairing keeps both switches and all occlusions together.
        values = np.stack(list(differences.values()))
        adjusted = values[:, -2:-1] - values[:, :1]
        intervals = exp.study.bootstrap(np.concatenate([values, adjusted], axis=1))
        for key, stats in zip(differences, intervals):
            for name, (mean, lo, hi) in zip(names+['part_mean_minus_clean'], stats.round(5).tolist()):
                paired.append(dict(group=group, samples=n, condition=name, contrast=key,
                                   delta_pp=mean, lower95_pp=lo, upper95_pp=hi))
    return summary, paired


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Check nvidia-smi and start AutoDL in GPU mode.')
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    print('Inference only. Verifying matched and spatial Mamba weights.')
    models, cfg, proof, visibility = load_models(args.data, device)
    train, val = pilot.split_data(args.data)
    if (len(val) != proof['validation_samples'] or np.intersect1d(train.indices, val.indices).size
            or len(train)+len(val) != 40091):
        raise ValueError('Pilot split mismatch.')
    del train
    with np.load(SOURCE/'predictions.npz') as old:
        if not (np.array_equal(old['source'], val.indices) and np.array_equal(old['labels'], val.label)
                and np.array_equal(old['conditions'], list(exp.PARTS))):
            raise ValueError('Mismatched archived validation data.')
        archived = {k: old[k] for k in ('standard', *ARMS)}
    settings = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                   text=True).strip(),
                    source=cfg, matched_sha256=proof['sha256']['matched.pt'],
                    archived_sha256=proof['sha256']['predictions.npz'],
                    modes=list(MODES), bootstrap=exp.study.REPEATS)
    path = OUT/'settings.json'
    if any(OUT.iterdir()) and (not path.is_file() or json.loads(path.read_text()) != settings):
        raise ValueError('Incompatible probe output directory.')
    pilot.write_json(path, settings)
    print(f'{len(val)} clips x 6 conditions x 2 networks x 4 mask settings.')
    pred, counts, missing = evaluate(models, val, device, cfg['batch'])
    if (counts.sum() != visibility['active_people'] or
            missing.tolist() != visibility['clean_all_zero_by_joint_1_based']):
        raise ValueError('Visibility audit changed.')
    changes = check_replay(pred, counts, missing, archived)
    print('Both masks on, prediction changes vs archive:', changes)
    pred = dict(standard=archived['standard'], **pred)
    summary, paired = report(pred, val.label, counts)
    focus = [row for row in paired if row['condition'] == 'part_mean' and (
        row['group'] == 'all' or row['contrast'].endswith(('_both_vs_empty', '_both_vs_joint')))]
    arrays = dict(source=val.indices, labels=val.label, active_people=counts,
                  conditions=np.array(list(exp.PARTS)), **pred)
    np.savez_compressed(OUT/'predictions.npz', **arrays)
    with np.load(OUT/'predictions.npz') as saved:
        if any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
            raise ValueError('Prediction readback failed.')
    hashes = {f: digest(OUT/f) for f in ('settings.json', 'predictions.npz')}
    for name, rows in [('summary.csv', summary), ('paired.csv', paired), ('focus.csv', focus)]:
        hashes[name] = exp.study.v3.save_checked(OUT/name, rows)
    pilot.write_json(OUT/'verified.json', dict(sha256=hashes, validation_samples=len(val),
                                              replay_changes=changes))
    print((OUT/'focus.csv').read_text())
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
            parser.error('Already complete. See focus.csv.')
        run(args)


if __name__ == '__main__':
    main()
