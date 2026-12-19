"""Frozen NTU60 pilot: what remains after XYZ correction, and where to intervene?"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.joint_noise import perturb
from model.joint_selection_probe import MODES, probe
from tools import run_joint_asu_evidence as study
from tools.autodl_shutdown import digest


pilot, v2 = study.pilot, study.v2
OUT = pilot.OUT.with_name('joint_selection_probe8')
SEEDS = study.SEEDS
GAUSS = tuple(study.GROUPS['gauss_mean'])
CASES = [(0, 'clean')] + [(s, c) for s in SEEDS for c in GAUSS]
CASES += [(pilot.SEED, c) for c in ('shift_40', 'velocity')]
PAIRS = ([('xyz', k) for k in ('baseline', 'mean5', 'bone_only', 'curvature_only')]
         + [(k, 'xyz') for k in ('delta_post', 'delta', 'bc', 'value', 'feature', 'feature_post')]
         + [('delta_post', k) for k in ('delta_shift', 'delta_raw', 'delta', 'feature_post')])


def diagnostic(clean, noisy):
    """Clean reference is used only after classification, never for intervention."""
    def relative(x, ref):
        return (x-ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-8)
    rows = {k:relative(noisy[k], clean[k]) for k in ('raw_xyz', 'corrected_xyz')}
    rows['corrected_to_raw_clean'] = relative(noisy['corrected_xyz'], clean['raw_xyz'])
    rows['xyz_clean_distortion'] = relative(clean['corrected_xyz'], clean['raw_xyz'])
    # Does the post-correction score locate unstable steps? Both weight maps
    # have the same mass per joint, but the second is shifted in time.
    count, _, length = noisy['post'].shape
    error = (noisy['xyz'] - clean['xyz']).reshape(count,-1,length).square().mean(1,keepdim=True)
    batch = len(noisy['xyz'])
    for name in ('post','shift'):
        w = noisy[name]
        mass = w.reshape(batch,-1).sum(1).clamp_min(1e-8)
        rows[name+'_weighted_step_rmse'] = ((w*error).reshape(batch,-1).sum(1)/mass).sqrt()
    for k in ('xyz', 'delta', 'delta_post', 'delta_shift', 'delta_raw'):
        rows[k+'_drift'] = relative(noisy[k], clean[k])
    # Compare against a common clean step too, to expose trivial oversmoothing.
    rows['post_to_xyz_clean'] = relative(noisy['delta_post'], clean['xyz'])
    rows['post_clean_distortion'] = relative(clean['delta_post'], clean['xyz'])
    return torch.stack(list(rows.values()), 1), list(rows)


def key(s, c):
    return f'{s}_{c}'


@torch.inference_mode()
def evaluate(model, val, device, batch):
    loader = DataLoader(val, batch_size=batch, shuffle=False, num_workers=0)
    pred, stats = {}, {}
    start = time.monotonic()
    cursor = 0
    for i, (x, labels, idx) in enumerate(loader):
        end = cursor + len(x)
        if not (np.array_equal(idx.numpy(), np.arange(cursor,end))
                and np.array_equal(labels.numpy(), val.label[cursor:end])):
            raise ValueError('Changed validation order.')
        for seed, cond in CASES:
            data = perturb(x, val.indices[cursor:end], cond, seed=seed).to(device)
            capture = {}
            outputs = probe(model, data, capture)
            if i == 0:
                torch.testing.assert_close(outputs['xyz'], model(data,'xyz'), atol=3e-4, rtol=2e-4)
            stack = torch.stack([outputs[k] for k in MODES], dim=1)
            if stack.shape != (len(x),len(MODES),60) or not stack.isfinite().all():
                raise ValueError('Invalid probe output.')
            name = key(seed,cond)
            if i == 0:
                pred[name] = np.empty((len(val),len(MODES)),dtype=np.int16)
            pred[name][cursor:end] = stack.argmax(-1).cpu().numpy()
            if cond == 'clean':
                clean = capture
            else:
                measures, fields = diagnostic(clean, capture)
                if i == 0:
                    stats[name] = np.zeros(len(fields), dtype=np.float64)
                stats[name] += measures.double().sum(0).cpu().numpy()
        cursor = end
        if i == 0 or (i+1)%10 == 0 or cursor == len(val):
            elapsed = time.monotonic()-start
            print(f'{cursor}/{len(val)} clips, all conditions. Estimated remaining inference '
                  f'{elapsed*(len(val)-cursor)/cursor/60:.1f} min.')
    if cursor != len(val) or not np.isfinite(list(stats.values())).all():
        raise ValueError('Incomplete diagnostics.')
    drift = [dict(seed=s,condition=c, **dict(zip(fields, (stats[key(s,c)]/len(val)).tolist())))
             for s,c in CASES[1:]]
    return pred, drift


def report(pred, labels):
    hits, summary = {}, []
    for s,c in CASES:
        guesses = pred[key(s,c)]
        if (guesses.shape != (len(labels),len(MODES)) or guesses.dtype.kind not in 'iu'
                or (guesses < 0).any() or (guesses >= 60).any()):
            raise ValueError('Invalid predictions.')
        hits[s,c] = (guesses == labels[:,None]).astype(np.float64)
    for s in SEEDS:
        hits[s,'gauss_mean'] = np.mean([hits[s,c] for c in GAUSS],axis=0)
    # Reduce all draws and strengths per clip before estimating paired intervals.
    hits['all','gauss_mean'] = np.mean([hits[s,'gauss_mean'] for s in SEEDS],axis=0)
    for c in GAUSS:
        hits['all',c] = np.mean([hits[s,c] for s in SEEDS],axis=0)
    for (s,c), a in hits.items():
        summary.append(dict(seed=s or 'clean',condition=c,
                            **dict(zip(MODES,(100*a.mean(0)).round(5).tolist()))))
    clean = hits[0,'clean']
    avg = hits['all','gauss_mean']
    def diffs(a):
        return np.stack([a[:,MODES.index(k)]-a[:,MODES.index(ref)] for k,ref in PAIRS])
    gain, cost = diffs(avg), diffs(clean)
    paired = study.bootstrap(np.stack([gain,cost,gain-cost],axis=1))
    rows = []
    for j,(mode,ref) in enumerate(PAIRS):
        score, lo, hi = paired[j,0].round(5).tolist()
        rows.append(dict(model=mode,reference=ref,gauss_pp=score,lo95=lo,hi95=hi,
                         clean_pp=round(float(paired[j,1,0]),5),
                         adjusted_pp=round(float(paired[j,2,0]),5),
                         **{f'seed{s}_pp':round(float(diffs(hits[s,'gauss_mean'])[j].mean()*100),5)
                            for s in SEEDS}))
        print(f'{mode} vs {ref}: {score:+.3f} pp [{lo:+.3f}, {hi:+.3f}]')
    return summary, rows


def run(args):
    device = torch.device('cuda',args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    print('Inference only. Checking pilot archive and NTU60 data.')
    cfg, proof = v2.source_info(args.source,digest(args.data,show_progress=True),standard_only=True)
    model = v2.restore(args.source,cfg,'standard',device).requires_grad_(False)
    train,val = pilot.split_data(args.data)
    if (len(val) != proof['validation_samples'] or np.intersect1d(train.indices,val.indices).size
            or len(train)+len(val) != 40091):
        raise ValueError('Pilot split mismatch.')
    del train
    with np.load(args.source/'predictions.npz') as old:
        if not (np.array_equal(val.indices,old['source']) and np.array_equal(val.label,old['labels'])):
            raise ValueError('Validation IDs or labels differ.')
        replay = {c:old[c+'_baseline'] for s,c in CASES if s in (0,pilot.SEED)}
    out = args.out
    cfg = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               source=cfg, checkpoint_sha256=proof['sha256']['standard.pt'],
               modes=list(MODES), cases=[list(item) for item in CASES],
               primary='delta_post vs xyz, gauss_mean', bootstrap=study.REPEATS)
    settings = out/'settings.json'
    if any(out.iterdir()) and (not settings.is_file() or json.loads(settings.read_text()) != cfg):
        raise ValueError('Incompatible output directory.')
    pilot.write_json(settings,cfg)
    print(f'{len(val)} held-out NTU60 training clips, {len(MODES)} modes, {len(CASES)} inputs/clip.')
    pred,drift = evaluate(model,val,device,cfg['source']['batch'])
    replay_changes = {}
    for c, expected in replay.items():
        col = pred[key(0 if c=='clean' else pilot.SEED,c)][:,MODES.index('baseline')]
        replay_changes[c] = int((col != expected).sum())
        if expected.shape != col.shape or replay_changes[c] > .01*len(val):
            raise ValueError(f'Pilot replay discrepancy >1% for {c}.')
    print('Baseline replay changed clips:',replay_changes)
    path = out/'predictions.npz'
    arrays = dict(source=val.indices, labels=val.label, modes=np.array(MODES), **pred)
    np.savez_compressed(path,**arrays)
    with np.load(path) as saved:
        if any(not np.array_equal(saved[k],v) for k,v in arrays.items()):
            raise ValueError('Prediction read-back failed.')
        summary,paired = report(saved,saved['labels'])
    files = {'settings.json':digest(settings),'predictions.npz':digest(path)}
    for name,rows in [('summary.csv',summary),('paired.csv',paired),('diagnostics.csv',drift)]:
        files[name] = study.v3.save_checked(out/name,rows)
    pilot.write_json(out/'verified.json',dict(sha256=files,validation_samples=len(val),
                                              replay_changes=replay_changes))
    print(f'Validated {out}. No shutdown requested.')


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=pilot.OUT)
    parser.add_argument('--data',type=Path,default=ROOT/'data/ntu/NTU60_CS.npz')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',type=int,default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out.parent/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is active.')
        if (args.out/'verified.json').exists():
            parser.error('Already complete. See paired.csv.')
        run(args)


if __name__ == '__main__':
    main()
