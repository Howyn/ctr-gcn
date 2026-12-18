"""Formal joint-noise study: two official splits, four trainings each, one noise draw."""
import argparse
import csv
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeders.feeder_ntu import Feeder
from feeders import feeder_ntu120_frame300 as xset
from model.joint_asu_v4 import FeatureModel, Model, MotionOnly
from tools import run_joint_asu_evidence as study
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.joint_asu_cost import profile


pilot = study.pilot
NAME = 'joint_asu_formal15'
BATCH = 32
SPLITS = {
    'ntu60/xsub': ('ntu/NTU60_CS.npz', 60, 40091, 16487),
    'ntu120/xset': ('ntu120/NTU120_CSub_frame300.npz', 120, 54468, 59477),
}
# Epochs 1-2: linear warm-up. Last 13 steps: cosine down to 1e-5.
RATES = [0.0005, 0.001] + [
    0.00001 + 0.000495 * (1. + math.cos(math.pi * i / 13)) for i in range(1, 14)]
ARMS = {'standard': FeatureModel, 'features': FeatureModel, 'motion_only': MotionOnly, 'single': Model}
VARIANTS = {'baseline': ('standard', 'standard'), 'feature_trained': ('features', 'features'),
            'motion_only': ('motion_only', 'motion_only'), 'single_trained': ('single', 'single'),
            'median': ('standard', 'standard'), 'xyz': ('standard', 'xyz')}
DRIFT = ('gauss_05', 'gauss_10', 'shift_40', 'rotate_arm')


class XSetClips(Feeder):
    """Use the verified X-Set row mapping, but keep the pilot's 64-frame XYZ transforms."""
    def load_data(self):
        self.archive = xset.Feeder(self.data_path, self.split)
        self.label = self.archive.label
        self.sample_name = self.archive.sample_name
        self.indices = xset.split_indices()[3][self.split == 'test']

    def raw_sample(self, index):
        return self.archive.raw_sample(index)


def dataset(path, split, classes, count):
    cls = XSetClips if classes == 120 else Feeder
    train = split == 'train'
    ds = cls(path, split=split, window_size=64, random_rot=train,
             p_interval=[.5, 1.] if train else [.95])
    if (len(ds) != count or len(np.unique(ds.indices)) != count
            or not np.array_equal(np.unique(ds.label), np.arange(classes))
            or (classes == 60 and ds.data.shape != (count, 3, 300, 25, 2))):
        raise ValueError(f'Unexpected {split} partition for {path}')
    if classes == 120 and any(int(name[1:4]) % 2 != int(not train) for name in ds.sample_name):
        raise ValueError('Wrong X-Set setup parity.')
    for i in (0, count // 2, count-1):
        clip, label, row = ds[i]
        if (clip.shape != (3, 64, 25, 2) or not np.isfinite(clip).all()
                or row != i or label != ds.label[i]):
            raise ValueError(f'Invalid {split} clip {i}')
    return ds


def configuration(split, revision, checksum):
    _, classes, train_count, test_count = SPLITS[split]
    return dict(split=split, commit=revision, data_sha256=checksum, classes=classes,
                train_count=train_count, test_count=test_count, epochs=len(RATES), lr=RATES,
                batch=BATCH, train_seed=pilot.TRAIN_SEED, noise_seed=pilot.SEED,
                frames=64, channels='XYZ', optimizer='AdamW', weight_decay=.01, clip_norm=5.,
                train_crop=[.5, 1.], train_rotation=True, test_crop=[.95], synthetic_train_noise=False,
                conditions=pilot.CONDITIONS, arms=list(ARMS), primary='gauss_mean',
                variants={study.NAMES[k]:list(v) for k, v in VARIANTS.items()},
                paired_repeats=study.REPEATS)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_complete(out, cfg):
    if not (out/'verified.json').exists():
        return False
    receipt = read_json(out/'verified.json')
    required = {'settings.json', 'environment.json', 'summary.csv', 'paired.csv', 'efficiency.csv',
                'state_drift.csv', 'drift_source_ids.npy', 'predictions.npz', 'primary.csv'}
    for arm in ARMS:
        required.update((arm+'.pt', arm+'_epochs.csv'))
    if (set(receipt['sha256']) != required or read_json(out/'settings.json') != cfg
            or any(digest(out/k) != h for k, h in receipt['sha256'].items())):
        raise ValueError(f'Incomplete or changed results at {out}')
    return True


def verify_training(out, cfg, arm, model):
    ck = torch.load(out/f'{arm}.pt', map_location='cpu', weights_only=True)
    with (out/f'{arm}_epochs.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if (ck['settings'] != cfg or ck['arm'] != arm or ck['epoch'] != len(RATES)
            or [int(row['epoch']) for row in rows] != list(range(1, len(RATES)+1))
            or [float(row['lr']) for row in rows] != RATES
            or any(not math.isfinite(float(row['loss'])) for row in rows)
            or not all(torch.isfinite(t).all() for t in ck['model'].values())):
        raise ValueError(f'Inconsistent weights or training history for {arm}')
    model.load_state_dict(ck['model'], strict=True)


def evaluate(models, ds, device, cfg, out):
    def capture(x, key, trace):
        arm, mode = VARIANTS[key]
        return models[arm](x, mode, trace)

    print('Measuring model costs and first-layer state drift.')
    clips = torch.stack([torch.as_tensor(ds[i][0]) for i in range(cfg['batch'])]).to(device)
    cost = profile(models, VARIANTS, clips)
    for row in cost:
        row['model'] = study.NAMES[row['model']]
        if not all(math.isfinite(v) and v > 0 for k, v in row.items() if k != 'model'):
            raise ValueError('Invalid efficiency measurement.')
    modes = ('baseline', 'feature_trained', 'motion_only', 'single_trained')
    drift, ids = pilot.diagnostics(capture, ds, device, modes, conditions=DRIFT)
    for row in drift:
        row['checkpoint'] = study.NAMES[row.pop('full_checkpoint_mode')]
        if row['active_people'] <= 0 or not np.isfinite(row['relative_state_drift']):
            raise ValueError('Invalid drift measurements.')
    np.save(out/'drift_source_ids.npy', ids)
    save = study.v3.save_checked
    hashes = {'efficiency.csv':save(out/'efficiency.csv', cost),
              'state_drift.csv':save(out/'state_drift.csv', drift),
              'drift_source_ids.npy':digest(out/'drift_source_ids.npy')}
    pred = pilot.predict(models, ds, device, cfg['batch'], VARIANTS,
                         seed=cfg['noise_seed'], test_classes=cfg['classes'])
    path = out/'predictions.npz'
    np.savez_compressed(path, labels=ds.label, source=ds.indices, **pred)
    with np.load(path) as saved:
        if (not np.array_equal(saved['source'], ds.indices)
                or not np.array_equal(saved['labels'], ds.label)
                or any(not np.array_equal(saved[k], v) for k, v in pred.items())):
            raise ValueError('Prediction archive read-back failed.')
        hits = study.correct(saved, ds.label, VARIANTS, classes=cfg['classes'])
    print('Computing paired bootstrap intervals from test clips.')
    summary, paired = study.report(hits, cfg['noise_seed'])
    if (len(summary) != len(study.GROUPS) or len(drift) != len(DRIFT)*len(modes)
            or len(cost) != len(VARIANTS) or not paired
            or any(not math.isfinite(r[k]) for r in paired for k in ('delta_pp', 'lo95', 'hi95'))):
        raise ValueError('Invalid evaluation tables.')
    primary = [row for row in summary if row['condition'] in ('clean', 'gauss_mean', 'gauss_10')]
    hashes.update({'predictions.npz':digest(path), 'summary.csv':save(out/'summary.csv', summary),
                   'paired.csv':save(out/'paired.csv', paired), 'primary.csv':save(out/'primary.csv', primary)})
    return hashes


def experiment(data, cfg, out, device):
    if check_complete(out, cfg):
        print(f"Already verified: {cfg['split']}")
        return
    out.mkdir(parents=True, exist_ok=True)
    settings = out/'settings.json'
    if settings.exists():
        if read_json(settings) != cfg:
            raise ValueError(f'Different settings in {out}. Do not mix runs.')
    elif any(out.iterdir()):
        raise ValueError(f'Directory without provenance: {out}')
    else:
        pilot.write_json(settings, cfg)
    env = out/'environment.json'
    if not env.exists():
        pilot.write_json(env, dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                  gpu=torch.cuda.get_device_name(device), training='BF16 autocast',
                                  inference='FP32, cuDNN TF32 enabled, matmul TF32 disabled'))
    hashes = {p.name:digest(p) for p in (settings, env)}
    train = dataset(data, 'train', cfg['classes'], cfg['train_count'])
    models = {}
    for i, (arm, cls) in enumerate(ARMS.items(), 1):
        print(f"[{cfg['split']}] training {i}/{len(ARMS)}: {arm}")
        model = pilot.fit(arm, train, cfg, out, device, partial(cls, num_class=cfg['classes']),
                          resumable=True)
        verify_training(out, cfg, arm, model)
        for name in (arm+'.pt', arm+'_epochs.csv'):
            hashes[name] = digest(out/name)
        models[arm] = model
    train_ids = train.indices
    del train
    gc.collect()
    test = dataset(data, 'test', cfg['classes'], cfg['test_count'])
    if cfg['classes'] == 120 and np.intersect1d(train_ids, test.indices).size:
        raise ValueError('X-Set train/test overlap.')
    hashes.update(evaluate(models, test, device, cfg, out))
    if any(digest(out/k) != v for k, v in hashes.items()):
        raise RuntimeError(f'Results changed during verification: {out}')
    pilot.write_json(out/'verified.json', dict(sha256=hashes, split=cfg['split'],
                                             test_samples=len(test)))
    check_complete(out, cfg)
    print(f"Verified {cfg['split']}. See {out}/primary.csv")


def run(args):
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 support required.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if args.shutdown:
        check_shutdown_command(pilot.SHUTDOWN)
    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    jobs = []
    # Check both archives and both classifier sizes before the long run.
    for split, (relative, classes, train_size, test_size) in SPLITS.items():
        data, out = args.data_root/relative, args.work_root/split/NAME
        print(f'Preflight: {split}, {data}')
        cfg = configuration(split, revision, digest(data, show_progress=True))
        jobs.append((data, cfg, out))
        if check_complete(out, cfg):
            continue
        if (out/'settings.json').exists() and read_json(out/'settings.json') != cfg:
            raise ValueError(f'Different experiment exists at {out}')
        for part, n in [('train', train_size), ('test', test_size)]:
            ds = dataset(data, part, classes, n)
            print(f'{split} {part}: {len(ds)} clips, {classes} classes')
            del ds
        for arm, cls in ARMS.items():
            pilot.preflight(device, BATCH, partial(cls, num_class=classes), (arm,))
        gc.collect()
        torch.cuda.empty_cache()
    if args.smoke_only:
        return
    for job in jobs:
        experiment(*job, device)
        gc.collect()
        torch.cuda.empty_cache()
    final = {}
    for _, cfg, out in jobs:
        if not check_complete(out, cfg):
            raise RuntimeError(f'Missing verified results at {out}')
        final[cfg['split']] = digest(out/'verified.json')
    pilot.write_json(args.work_root/f'{NAME}_both.json', final)
    print('Both official splits verified.', final)
    if args.shutdown:
        print('Requesting AutoDL shutdown.', flush=True)
        os.sync()
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--work-root', type=Path, default=ROOT/'work_dir')
    parser.add_argument('--device', type=int, default=0)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--shutdown', action='store_true')
    flags.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    lock_dir = args.work_root/'ntu60/xsub'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir/'.joint_asu_pilot.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is active.')
        if (args.work_root/f'{NAME}_both.json').exists() and not args.smoke_only:
            parser.error('Already finished. No new training or shutdown requested.')
        run(args)


if __name__ == '__main__':
    main()
