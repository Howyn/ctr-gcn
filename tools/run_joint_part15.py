"""Lock the source-filter decision on NTU60 development, then train two arms per split."""
import argparse
import csv
from functools import partial
import gc
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.joint_visible import Matched, Model, tree_order
from tools import run_joint_asu_formal as base
from tools import run_joint_mask_factorial as dev
from tools import run_joint_visible_probe as probe
from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown

pilot, exp = base.pilot, dev.exp
NAME = 'joint_part15'
NEW = {'matched': Matched, 'fixed': Model}
VARIANTS = {'standard': ('standard',), 'matched': ('empty', 'matched', 'guard'),
            'fixed': ('fixed_empty', 'fixed', 'guard_fixed')}
MODES = tuple(m for variants in VARIANTS.values() for m in variants)
PAIRS = (('empty', 'standard'), ('matched', 'empty'), ('matched', 'standard'),
         ('fixed', 'matched'), ('fixed', 'standard'), ('fixed', 'fixed_empty'),
         ('guard', 'matched'), ('guard_fixed', 'fixed'), ('guard', 'standard'),
         ('guard_fixed', 'guard'), ('guard_fixed', 'standard'))
RULE = 'both source contrasts: part_mean lower95 > 0, without_hands_mean >= 0, clean >= -0.2 pp'


class Evaluation:
    """One trained network, predeclared inference controls, fixed order throughout."""
    def __init__(self, model):
        self.model = model

    def named_parameters(self):
        return self.model.named_parameters()

    def __call__(self, x, mode):
        if self.model.training:
            raise RuntimeError('Evaluation requires frozen BN.')
        if mode in ('standard', 'matched', 'fixed'):
            return self.model(x, mode)
        if mode in ('empty', 'fixed_empty'):
            return self.model.masked_logits(x, empty_only=True)
        if mode in ('guard', 'guard_fixed'):
            return self.model.masked_logits(x, filter_sources=True)
        raise ValueError(mode)


def choose(paired):
    rows = {(r['contrast'], r['condition']): r for r in paired}
    passed = {}
    for pair in ('guard_vs_matched', 'guard_fixed_vs_fixed'):
        passed[pair] = (rows[pair, 'part_mean']['lower95_pp'] > 0
                        and rows[pair, 'without_hands_mean']['delta_pp'] >= 0
                        and rows[pair, 'clean']['delta_pp'] >= -.2)
    use = all(passed.values())
    return dict(rule=RULE, passed=passed, main='guard' if use else 'matched',
                full='guard_fixed' if use else 'fixed')


def check_archive(folder, split, checksum):
    cfg = base.read_json(folder/'settings.json')
    receipt = base.read_json(folder/'verified.json')
    if cfg != base.configuration(split, cfg['commit'], checksum) or receipt['split'] != split:
        raise ValueError(f'Unexpected original formal15 settings: {folder}')
    for name in ('settings.json', 'standard.pt', 'standard_epochs.csv', 'predictions.npz'):
        if digest(folder/name) != receipt['sha256'][name]:
            raise ValueError(f'Changed baseline artifact: {folder/name}')
    net = base.FeatureModel(num_class=cfg['classes'])
    base.verify_training(folder, cfg, 'standard', net)
    return net.eval(), receipt['sha256']['standard.pt']


def initialize(folder, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'settings.json'
    if path.exists():
        if base.read_json(path) != cfg:
            raise ValueError(f'Different experiment at {folder}. Do not overwrite it.')
    elif any(folder.iterdir()):
        raise ValueError(f'Cannot identify existing files in {folder}.')
    else:
        pilot.write_json(path, cfg)


def verified(folder, required):
    path = folder/'verified.json'
    if not path.exists():
        return False
    saved = base.read_json(path)['sha256']
    if set(saved) != set(required) or any(digest(folder/k) != saved[k] for k in required):
        raise ValueError(f'Incomplete or changed results: {folder}')
    return True


def record(folder, required, **info):
    hashes = {k: digest(folder/k) for k in required}
    pilot.write_json(folder/'verified.json', dict(sha256=hashes, **info))
    if not verified(folder, required):
        raise RuntimeError('Receipt not saved.')


def compare(pred, ds, classes, contrasts):
    return probe.report(pred, ds.label, modes=tuple(pred), contrasts=contrasts,
                        shuffles=None, classes=classes)


def save_tables(folder, ds, pred, summary, paired, costs):
    arrays = dict(source=ds.indices, labels=ds.label, conditions=np.array(list(exp.PARTS)), **pred)
    np.savez_compressed(folder/'predictions.npz', **arrays)
    with np.load(folder/'predictions.npz') as saved:
        if any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
            raise ValueError('Prediction readback failed.')
    for name, rows in [('summary.csv', summary), ('paired.csv', paired), ('cost.csv', costs)]:
        base.study.v3.save_checked(folder/name, rows)
    print((folder/'summary.csv').read_text())


COMMON = ['settings.json', 'summary.csv', 'paired.csv', 'cost.csv', 'predictions.npz']
LOCKED = COMMON + ['decision.json']
OFFICIAL = COMMON + ['primary.csv', 'environment.json'] + [
    arm+suffix for arm in NEW for suffix in ('.pt', '_epochs.csv')]


def lock_development(folder, data, device, revision):
    if verified(folder, LOCKED):
        cfg = base.read_json(folder/'settings.json')
        if cfg['commit'] != revision or cfg['rule'] != RULE:
            raise ValueError('Keep the original code revision for a locked run.')
        return base.read_json(folder/'decision.json')
    print('Checking the two 8-epoch development weights. No new pilot training.')
    models, old, proof, visibility = dev.load_models(data, device)
    cfg = dict(commit=revision, rule=RULE, pilot=old, matched_sha256=proof['sha256']['matched.pt'],
               archive_sha256=proof['sha256']['predictions.npz'], parts=exp.PARTS)
    initialize(folder, cfg)
    train, val = pilot.split_data(data)
    if (len(val) != proof['validation_samples'] or np.intersect1d(train.indices, val.indices).size
            or len(train)+len(val) != 40091):
        raise ValueError('Development split mismatch.')
    del train
    pred, costs, replay = {}, [], {}
    with np.load(dev.SOURCE/'predictions.npz') as saved:
        if not (np.array_equal(saved['source'], val.indices) and np.array_equal(saved['labels'], val.label)
                and np.array_equal(saved['conditions'], list(exp.PARTS))):
            raise ValueError('Changed order of pilot clips or parts.')
        for key, model in models.items():
            original, candidate = VARIANTS[key][1:]
            result, audit, cost = exp.evaluate(Evaluation(model), (original, candidate), val,
                                               device, old['batch'])
            changes = (result[original] != saved[original]).sum(1)
            if audit != visibility or changes.max() > .01*len(val):
                raise ValueError(f'Check {key} development replay: {changes}')
            pred.update(result)
            replay[key] = changes.tolist()
            costs.extend(cost)
    summary, paired = compare(pred, val, 60, (('guard', 'matched'), ('guard_fixed', 'fixed')))
    decision = choose(paired)
    save_tables(folder, val, pred, summary, paired, costs)
    pilot.write_json(folder/'decision.json', decision)
    record(folder, LOCKED, replay_changes=replay, validation_samples=len(val))
    return decision


def evaluate(folder, original, networks, test, cfg, device):
    pred, costs, visibility = {}, [], None
    for arm, model in networks.items():
        print(f"Evaluating {cfg['split']} {arm} on {len(test)} clips.")
        results, audit, cost = exp.evaluate(Evaluation(model), VARIANTS[arm], test, device,
                                           cfg['batch'], classes=cfg['classes'])
        if visibility is not None and visibility != audit:
            raise ValueError('Visibility mismatch.')
        visibility = audit
        pred.update(results)
        costs.extend(cost)
    with np.load(original/'predictions.npz') as prev:
        if not (np.array_equal(prev['labels'], test.label) and np.array_equal(prev['source'], test.indices)):
            raise ValueError('Archive and official test rows differ.')
        old = prev['clean_baseline']
        changes = int((old != pred['standard'][0]).sum())
        if old.shape != test.label.shape or changes > .01*len(test):
            raise ValueError(f'Clean baseline replay discrepancy: {changes}')
    summary, paired = compare(pred, test, cfg['classes'], PAIRS)
    save_tables(folder, test, pred, summary, paired, costs)
    main, full = cfg['decision']['main'], cfg['decision']['full']
    primary = [dict(condition=row['condition'], baseline=row['standard'], main=row[main],
                    full=row[full], main_mode=main, full_mode=full) for row in summary]
    base.study.v3.save_checked(folder/'primary.csv', primary)
    record(folder, OFFICIAL, clean_replay_changes=changes, visibility=visibility,
           test_samples=len(test), train_seed=cfg['train_seed'])


def paper_tables(work, decision):
    def rows(folder, name):
        with (folder/name).open(encoding='utf8', newline='') as stream:
            return list(csv.DictReader(stream))

    labels = dict(standard='时序基线', empty='仅空人物屏蔽', matched='中间层屏蔽',
                  guard='中间层屏蔽＋源关节过滤', fixed_empty='空间扫描＋仅空人物屏蔽',
                  fixed='中间层屏蔽＋空间扫描', guard_fixed='中间层屏蔽＋源关节过滤＋空间扫描')
    main, full = decision['main'], decision['full']
    report = ['# 身体部位遮挡下的骨架动作识别', '',
              f"开发集锁定的主模块为{labels[main]}，完整模型为{labels[full]}。",
              '单训练种子，干净训练。测试时对采样后的 64 帧中所有人物的指定关节置零。'
              '表中为 Top-1（%），五部位均值不含干净条件。固定权重切换推理方式不计为独立训练。',
              '差值单位为百分点。95% 区间按片段配对重采样，不涵盖重新训练的波动。']
    for split, title in [('ntu60/xsub', 'NTU60 X-Sub'), ('ntu120/xset', 'NTU120 X-Set')]:
        folder = work/split/NAME
        summary = {r['condition']: r for r in rows(folder, 'summary.csv')}
        paired = {(r['contrast'], r['condition']): r for r in rows(folder, 'paired.csv')}
        cost = {r['mode']: r for r in rows(folder, 'cost.csv')}
        report += ['', '## '+title, '', '### 主表', '',
                   '|方法|干净|左臂|右臂|双手|双腿|躯干|五部位均值|参数量|',
                   '|---|---:|---:|---:|---:|---:|---:|---:|---:|']

        def line(key):
            vals = '|'.join(f"{float(summary[c][key]):.3f}" for c in [*exp.PARTS, 'part_mean'])
            return f"|{labels[key]}|{vals}|{cost[key]['parameters']}|"

        header = report[-2:]
        report.extend(line(k) for k in ('standard', main, full))
        report += ['', '### 全部对照', '', *header]
        report.extend(line(k) for k in MODES)
        report += ['', '### 增量及不确定性', '',
                   '|比较（前减后）|干净|五部位均值|95% 区间|去掉双手后|扣除干净差后|',
                   '|---|---:|---:|---:|---:|---:|']
        for a, b in PAIRS:
            key = a+'_vs_'+b
            mid = paired[key, 'part_mean']
            vals = [float(paired[key, c]['delta_pp']) for c in
                    ('clean', 'part_mean', 'without_hands_mean', 'part_mean_minus_clean')]
            lo, hi = float(mid['lower95_pp']), float(mid['upper95_pp'])
            report.append(f'|{a} − {b}|{vals[0]:+.3f}|{vals[1]:+.3f}|[{lo:+.3f}, {hi:+.3f}]|'
                          f'{vals[2]:+.3f}|{vals[3]:+.3f}|')
    report += ['', '## 对照名称', ''] + [f'- {k} 为 {v}' for k, v in labels.items()]
    path = work/f'{NAME}_paper.md'
    content = '\n'.join(report)+'\n'
    path.write_text(content, encoding='utf8')
    if path.read_text(encoding='utf8') != content:
        raise ValueError('Cannot verify generated tables.')
    return digest(path)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Start AutoDL in GPU mode.')
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 support required.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if args.shutdown:
        check_shutdown_command(pilot.SHUTDOWN)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    work = ROOT/'work_dir'
    lock = work/'ntu60/xsub'/f'{NAME}_dev'
    decision = lock_development(lock, ROOT/'data'/base.SPLITS['ntu60/xsub'][0], device, revision)
    print('Locked before formal evaluation:', decision)
    if args.dev_only:
        return
    gc.collect()
    jobs = []
    # Verify both splits and run real CUDA preflights before spending hours on either.
    for split, (relative, classes, n, k) in base.SPLITS.items():
        data = ROOT/'data'/relative
        folder, original = work/split/NAME, work/split/base.NAME
        print(f'Preflight {split}: validating archived clean 15-epoch baseline.')
        checksum = digest(data, show_progress=True)
        if split == 'ntu60/xsub' and checksum != base.read_json(lock/'settings.json')['pilot']['pilot']['source']['data_sha256']:
            raise ValueError('Development and formal data differ.')
        baseline, weight_hash = check_archive(original, split, checksum)
        cfg = dict(split=split, classes=classes, commit=revision, data_sha256=checksum,
                   train_count=n, test_count=k, batch=base.BATCH, train_seed=pilot.TRAIN_SEED,
                   lr=base.RATES, epochs=len(base.RATES), optimizer='AdamW', weight_decay=.01,
                   clip_norm=5., frames=64, channels='XYZ', train_crop=[.5, 1.], test_crop=[.95],
                   train_rotation=True, train_occlusion=False, parts=exp.PARTS, decision=decision,
                   decision_sha256=digest(lock/'verified.json'), baseline_sha256=weight_hash,
                   order_1_based=(tree_order()+1).tolist(), bootstrap=base.study.REPEATS,
                   arms=list(NEW), modes=list(MODES), primary='part_mean')
        initialize(folder, cfg)
        if not verified(folder, OFFICIAL):
            for arm, cls in NEW.items():
                pilot.preflight(device, base.BATCH, partial(cls, num_class=classes), (arm,))
            for partition, count in [('train', n), ('test', k)]:
                ds = base.dataset(data, partition, classes, count)
                del ds
                gc.collect()
        jobs.append((data, folder, original, cfg, baseline))
    for data, folder, original, cfg, baseline in jobs:
        if verified(folder, OFFICIAL):
            print(f'Already verified: {folder}')
            continue
        env = folder/'environment.json'
        if not env.exists():
            pilot.write_json(env, dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                                       cuda=torch.version.cuda, train='BF16', inference='FP32'))
        networks = {'standard': baseline.to(device)}
        train = base.dataset(data, 'train', cfg['classes'], cfg['train_count'])
        for arm, cls in NEW.items():
            print(f"Training {cfg['split']} {arm}.")
            model = pilot.fit(arm, train, cfg, folder, device, partial(cls, num_class=cfg['classes']),
                              resumable=True)
            base.verify_training(folder, cfg, arm, model)
            networks[arm] = model.eval()
        train_ids = train.indices.copy()
        del train
        gc.collect()
        test = base.dataset(data, 'test', cfg['classes'], cfg['test_count'])
        if cfg['classes'] == 120 and np.intersect1d(train_ids, test.indices).size:
            raise ValueError('X-Set train/test overlap.')
        evaluate(folder, original, networks, test, cfg, device)
        baseline.cpu()
        del networks, test, model
        gc.collect()
        torch.cuda.empty_cache()
    final = {}
    for _, folder, _, cfg, _ in jobs:
        if not verified(folder, OFFICIAL):
            raise ValueError(f'Incomplete output: {folder}')
        final[cfg['split']] = digest(folder/'verified.json')
    path = work/f'{NAME}_both.json'
    receipt = dict(decision=decision, verified=final, tables_sha256=paper_tables(work, decision))
    pilot.write_json(path, receipt)
    if base.read_json(path) != receipt:
        raise ValueError('Final receipt readback failed.')
    print(f'Both splits verified: {path}')
    if args.shutdown:
        os.sync()
        print('Requesting AutoDL shutdown.')
        request_shutdown(pilot.SHUTDOWN)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--dev-only', action='store_true')
    flags.add_argument('--shutdown', action='store_true')
    args = parser.parse_args()
    work = ROOT/'work_dir'
    with (work/'ntu60/xsub/.joint_asu_pilot.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another joint experiment is running.')
        if (work/f'{NAME}_both.json').exists():
            parser.error('Already complete. No retraining or shutdown.')
        run(args)


if __name__ == '__main__':
    main()
