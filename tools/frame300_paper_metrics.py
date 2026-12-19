"""Paired, per-sequence reports for the frozen 30-epoch study."""
import numpy as np

from tools.run_frame_occlusion import write_csv

COUNTS = (10, 20, 30, 40, 50)
MODELS = ('ctrgcn_li', 'parallel_li', 'finetune', 'forward', 'gfc', 'full',
          'only_unfillable', 'any_unfilled')
GROUPS = ('complete', 'partial', 'unfillable', 'hidden')
CONTRASTS = (
    ('full', 'parallel_li'), ('full', 'ctrgcn_li'), ('full', 'finetune'),
    ('finetune', 'parallel_li'), ('gfc', 'parallel_li'), ('gfc', 'forward'),
    ('full', 'gfc'), ('full', 'only_unfillable'), ('full', 'any_unfilled'),
)


def accuracy(hits, mask):
    return float(hits[mask].mean() * 100) if mask.any() else ''


def changes(left, right, mask):
    fixes = int((mask & left & ~right).sum())
    breaks = int((mask & ~left & right).sum())
    return dict(fixed=fixes, broken=breaks, net=fixes - breaks,
                delta_pp=float(100 * (fixes - breaks) / mask.sum()) if mask.any() else '')


def paired_mean(masks, differences, draws=2000):
    """Resample sequence IDs, never individual windows. Reweight each length separately."""
    keep = masks.any(axis=0)
    eligible = masks[:, keep].astype(float)
    values = differences[:, keep, :] * eligible[:, :, None]
    if not eligible.sum(axis=1).all():
        raise ValueError('Empty length stratum')
    point = (values.sum(axis=1) / eligible.sum(axis=1)[:, None]).mean(axis=0)
    rng = np.random.default_rng(2026)
    samples = []
    n = eligible.shape[1]
    matrix = np.concatenate([eligible[..., None], values], axis=2).transpose(1, 0, 2).reshape(n, -1)
    for start in range(0, draws, 32):
        batch = min(32, draws - start)
        weights = np.array([np.bincount(rng.integers(n, size=n), minlength=n)
                            for _ in range(batch)], dtype=float)
        totals = (weights @ matrix).reshape(batch, len(masks), -1)
        if not totals[:, :, 0].all():
            raise ValueError('Bootstrap replicate has an empty length stratum')
        samples.append((totals[:, :, 1:] / totals[:, :, :1]).mean(axis=1))
    bounds = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    return np.vstack([point, bounds]).T * 100


def report(out, records, draws=2000):
    # Each record is in original test order, including placeholders for ineligible rows.
    summary, details, paired, groups, intervals, positions = [], [], [], [], [], []
    levels = (0, *COUNTS)
    clean = records['aligned', 0]
    n = len(clean['label'])
    for mode in ('aligned', 'aligned_matched', 'original'):
        hits_by_count = []
        eligible = []
        rows = []
        for count in levels:
            record = records['original' if mode == 'original' and count else 'aligned', count]
            np.testing.assert_array_equal(record['label'], clean['label'])
            np.testing.assert_array_equal(record['length'], clean['length'])
            mask = np.ones(n, dtype=bool) if mode == 'aligned' else clean['length'] > count
            if not mask.any() or not np.all(record['start'][mask] >= 0):
                raise ValueError(f'Missing predictions: {mode} {count}')
            hits = {name: record[name] == record['label'] for name in MODELS}
            row = dict(protocol=mode, frames=count, samples=int(mask.sum()),
                       **{k: accuracy(v, mask) for k, v in hits.items()})
            details.append(row)
            rows.append(row)
            for left, right in CONTRASTS:
                paired.append(dict(protocol=mode, frames=count, contrast=f'{left}_vs_{right}',
                                   samples=int(mask.sum()), **changes(hits[left], hits[right], mask)))
            if not count:
                continue
            eligible.append(mask)
            hits_by_count.append(np.stack([hits[a].astype(float) - hits[b]
                                           for a, b in CONTRASTS], axis=1))
            for index, group in enumerate(GROUPS):
                chosen = mask & (record['group'] == index)
                groups.append(dict(protocol=mode, frames=count, group=group, samples=int(chosen.sum()),
                                   share_pct=float(100 * chosen.sum() / mask.sum()),
                                   weight0_top1=accuracy(hits['gfc'], chosen),
                                   actual_top1=accuracy(hits['full'], chosen),
                                   weight1_top1=accuracy(hits['any_unfilled'], chosen)
                                   if index in (1, 2) else '',
                                   **changes(hits['full'], hits['gfc'], chosen),
                                   **{'vs_switch_' + k: v for k, v in
                                      changes(hits['full'], hits['any_unfilled'], chosen).items()}))
            if sum(g['samples'] for g in groups[-4:]) != row['samples']:
                raise ValueError('Incomplete group coverage')
            offset = record['start'] % record['length']
            location = np.select([record['length'] <= count, offset + count > record['length'],
                                  offset == 0, offset + count == record['length']],
                                 ['all', 'wrap', 'prefix', 'suffix'], default='interior')
            for part in ('all', 'wrap', 'prefix', 'suffix', 'interior'):
                chosen = mask & (location == part)
                positions.append(dict(protocol=mode, frames=count, position=part,
                                      samples=int(chosen.sum()),
                                      unfillable=int((chosen & (record['group'] == 2)).sum()),
                                      **{k: accuracy(hits[k], chosen)
                                         for k in ('parallel_li', 'gfc', 'full', 'finetune')},
                                      **changes(hits['full'], hits['gfc'], chosen)))
        for name in MODELS:
            summary.append(dict(protocol=mode, model=name,
                                **{f'frames_{r["frames"]}': r[name] for r in rows},
                                occluded_mean=float(np.mean([r[name] for r in rows[1:]]))))
        ci = paired_mean(np.array(eligible), np.array(hits_by_count), draws)
        for (left, right), (point, low, high) in zip(CONTRASTS, ci):
            if not np.isclose(point, np.mean([r[left] - r[right] for r in rows[1:]])):
                raise ValueError('Inconsistent aggregate')
            intervals.append(dict(protocol=mode, contrast=f'{left}_vs_{right}',
                                  mean_pp=point, lower95_pp=low, upper95_pp=high))
    tables = dict(summary=summary, by_frame=details, paired=paired, groups=groups,
                  positions=positions, paired_mean=intervals)
    for name, data in tables.items():
        write_csv(out / f'{name}.csv', data)
    return [f'{name}.csv' for name in tables]
