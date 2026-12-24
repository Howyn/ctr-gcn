"""Paired window sensitivity and reproducible skeleton cases for frozen CTR-PM/MRC/VSM."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LENGTHS = (10, 20, 30, 40, 50)


def report(d, protocol, record, keep, group):
    labels = record['label'][keep, None]
    hit = record['pred'][keep] == labels
    li, mrc, full = hit.T
    if not len(hit):
        raise ValueError('No eligible clips')
    return dict(frames=d, protocol=protocol, group=group, n=len(hit),
                excluded=len(keep)-len(hit), active=int((record['gate'][keep] > 0).sum()),
                li=100*li.mean(), mrc=100*mrc.mean(), full=100*full.mean(),
                full_vs_li_pp=100*(full.mean()-li.mean()),
                full_vs_mrc_pp=100*(full.mean()-mrc.mean()),
                fixed=int((full & ~li).sum()), broken=int((~full & li).sum()))


def choose(r):
    li, mrc, full = (r['pred'] == r['label'][:, None]).T
    # First qualifying test index, never ranked by confidence or visual appeal.
    groups = [('MRC correction', ~li & mrc & full & (r['gate'] == 0) & r['filled']),
              ('VSM correction', ~mrc & full & (r['gate'] == 1) & ~r['filled']),
              ('Failure', li & ~full)]
    return [(name, int(np.flatnonzero(mask)[0]), int(mask.sum()))
            for name, mask in groups if mask.any()]


def draw(rows, edges, path):
    from PIL import Image, ImageDraw, ImageFont
    w, h = 2100, 604
    img = Image.new('RGB', (w, h*len(rows)), 'white')
    pen = ImageDraw.Draw(img)

    def label(x, y, text, size=34, color='#1b3549'):
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError:
            if sys.platform == 'win32':
                font = ImageFont.truetype('arial.ttf', size)
            else:
                from matplotlib import font_manager
                font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), size)
        pen.text((x, y), text, fill=color, font=font)

    for j, (info, raw, interp, mask) in enumerate(rows):
        y = j*h
        times = info['times']
        ids = ['truth', 'li', 'mrc', 'full']
        title = '     '.join(f'{key.upper()}  A{info[key]:03d}' for key in ids)
        label(30, y+6, f"({chr(97+j)})  {info['type']}     |     {title}", 38)
        obs = np.any(raw != 0, axis=(0, 2))
        xy = raw[:2].transpose(1, 3, 2, 0)[obs].reshape(-1, 2)
        center = (xy.min(0)+xy.max(0))/2
        scale = min(182, 158) / max(float(np.ptp(xy, axis=0).max()), .01)
        for k, t in enumerate(times):
            x = 360+k*240
            hidden = info['start'] <= t < info['stop']
            label(x-54, y+58, f't={t}', 28)
            for line, data in enumerate((raw, interp)):
                cy = y+202+line*220
                if k == 0:
                    label(26, cy-20, ('Original', 'After LI')[line])
                if hidden:
                    pen.rectangle((x-119, cy-103, x+119, cy+103), fill='#fff1dc')
                for m in range(2):
                    if not (mask[m, t] if line and hidden else obs[t, m]):
                        continue
                    pts = (data[:2, t, :, m].T-center)*[scale, -scale]+[x, cy]
                    color = '#bd5808' if line and hidden else ('#155782', '#148374')[m]
                    for u, v in edges:
                        pen.line([tuple(pts[u]), tuple(pts[v])], fill=color, width=5)
                    for px, py in pts:
                        pen.ellipse((px-4, py-4, px+4, py+4), fill=color)
                if line and hidden and not mask[:, t].any():
                    label(x-63, cy-18, 'Missing', 30, '#98430e')
        label(30, y+542, f"NTU60 X-Sub     Test index {info['index']}     Masked interval [{info['start']}, {info['stop']})     Orange: interpolated pose", 29)
        pen.line((24, y+h-6, w-24, y+h-6), fill='#b9c8ce', width=2)
    img.save(path, dpi=(350, 350))


def cases(test, result, folder):
    from feeders.feeder_ntu_frame300 import visible_evidence_features
    from graph.ntu_rgb_d import inward
    rows = []
    for name, k, count in choose(result):
        i, start = int(result['id'][k]), int(result['start'][k])
        stop = start+30
        raw = test.raw_sample(i)
        data, repaired, _, gate = visible_evidence_features(raw, start, 30, original_window=True)
        length = int(result['length'][k])
        times = np.unique(np.rint(np.linspace(max(0, start-10), min(length-1, stop+9), 8)).astype(int))
        info = dict(type=name, candidates=count, index=i, start=start, stop=stop,
                    times=times.tolist(), gate=float(gate), truth=int(result['label'][k])+1)
        info.update(zip(('li','mrc','full'), (result['pred'][k]+1).tolist()))
        rows.append((info, raw, data[:3], repaired))
    if rows:
        draw(rows, inward, folder/'cases.png')
    (folder/'cases.json').write_text(json.dumps([r[0] for r in rows], indent=2))


def evaluate(test, starts, d, original, predict, config, device):
    import torch
    from tools import run_frame300_paper_controls as pc
    dataset = pc.Cases(test, starts, d, original)
    batches = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False,
                                           num_workers=min(2, config['num_worker']), pin_memory=True)
    preds, gates, fills = [], [], []
    with torch.inference_mode(), torch.autocast('cuda', enabled=config['amp'], dtype=torch.float16):
        for j, (idx, data, repaired, observed, gate) in enumerate(batches):
            np.testing.assert_array_equal(idx.numpy(), dataset.indices[j*32:j*32+len(idx)])
            scores = predict(*(v.to(device, non_blocking=True) for v in (data, repaired, observed, gate)))
            if not torch.isfinite(scores).all():
                raise ValueError('Nonfinite logits')
            preds.append(scores.argmax(-1).cpu().numpy())
            gates.append(gate.numpy())
            fills.append(repaired.flatten(1).any(1).numpy())
            if (j+1) % 300 == 0 or j+1 == len(batches):
                print(f'  {j+1}/{len(batches)} batches', flush=True)
    ids = dataset.indices
    return dict(id=ids, start=starts[ids], label=np.asarray(test.label)[ids],
                gate=np.concatenate(gates), filled=np.concatenate(fills), pred=np.concatenate(preds))


def run(job, out):
    from tools import run_frame300_single_stream as ss
    pc, fw = ss.pc, ss.fw
    out.mkdir(parents=True, exist_ok=True)
    config, device, model, gfc, source, vsm, hashes = ss.load_single(job)
    test, windows = fw.checked_test(config, job.out/'windows.npz', test_samples=job.split_sizes['test'])
    lengths = pc.lengths(test)
    def predict(*batch):
        return ss.probe.logits(model, (gfc, None, vsm), *batch, fw.MODES)
    folder = job.out/ss.budget.NAME
    pc.check_hash(folder/'summary.csv', pc.read(folder/'verified.json')['sha256']['summary.csv'])
    reference = {r['model']: r for r in ss.budget.read_csv(folder/'summary.csv')}
    settings = dict(split=job.split_name, seed=pc.MASK_SEED, source=source, hashes=hashes,
                    windows=fw.digest(job.out/'windows.npz'), script=fw.digest(Path(__file__)))
    meta = out/'settings.json'
    if meta.exists() and pc.read(meta) != settings:
        raise ValueError('Changed inputs, use a new output directory')
    fw.json_write(meta, settings)
    rows = []
    for d in LENGTHS:
        starts = pc.original_starts(lengths, d)
        keep = lengths > d
        if not np.array_equal(starts >= 0, keep) or np.any(starts[keep]+d > lengths[keep]):
            raise ValueError('Invalid original timeline')
        for key, pos in [('aligned', windows[d]), ('original', starts)]:
            print(job.split_name, key, d, flush=True)
            path = out/f'{key}_{d}.npz'
            if not path.exists():
                record = evaluate(test, pos, d, key=='original', predict, config, device)
                record['length'] = lengths[record['id']]
                tmp = path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, **record)
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as z:
                r = dict(z)
            np.testing.assert_array_equal(r['id'], np.flatnonzero(pos >= 0))
            np.testing.assert_array_equal(r['start'], pos[r['id']])
            np.testing.assert_array_equal(r['label'], np.asarray(test.label)[r['id']])
            if key == 'aligned':
                replay = report(d,key,r,np.ones(len(test),bool),'all')
                for metric, name in [('mrc','mrc'), ('full','single')]:
                    if abs(replay[metric]-float(reference[name][f'frames_{d}'])) > pc.REPLAY_PP:
                        raise ValueError(f'Archive mismatch {d}: {metric}')
                rows.append(replay)
                selected = {k:v[keep] for k,v in r.items()}
            else:
                selected = r
                if d == 30 and not job.ntu120_xset:
                    cases(test, r, out)
            row = report(d,key,selected,np.ones(keep.sum(),bool),'paired')
            row['excluded'] = int((~keep).sum())
            rows.append(row)
            print(row, flush=True)
            fw.write_csv(out/'by_frame.csv', rows)
    summary = []
    for key in ('aligned','original'):
        subset = [r for r in rows if r['group']=='paired' and r['protocol']==key]
        summary.append(dict(split=job.split_name, protocol=key, **{
            field: np.mean([r[field] for r in subset])
            for field in ('li','mrc','full','full_vs_li_pp','full_vs_mrc_pp')}))
    fw.write_csv(out/'summary.csv',summary)
    fw.json_write(out/'verified.json',dict(settings=settings, sha256={
        f.name:fw.digest(f) for f in out.iterdir() if f.is_file() and f.name!='verified.json'}))
    return summary


def main():
    import fcntl
    import torch
    from tools import run_frame300_single_stream as ss
    from PIL import ImageFont
    try:
        ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        from matplotlib import font_manager
        ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 34)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--out', type=Path, default=ROOT/'work_dir/frame300_window_check')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.device)
        results = []
        for job in ss.budget.experiments(args.device):
            print('Checking archived inputs:', job.split_name, flush=True)
            results.extend(run(job,args.out/('ntu120' if job.ntu120_xset else 'ntu60')))
            torch.cuda.empty_cache()
        ss.fw.write_csv(args.out/'comparison.csv',results)
        with ZipFile(args.out/'paper_results.zip', 'w', ZIP_DEFLATED) as pack:
            for pattern in ('*.csv', '*/*.csv', '*/*.json', 'ntu60/cases.png'):
                for path in args.out.glob(pattern):
                    pack.write(path, path.relative_to(args.out))
        print('Both splits verified:',args.out, flush=True)


if __name__ == '__main__':
    main()
