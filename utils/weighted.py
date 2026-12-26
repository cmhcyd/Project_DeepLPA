"""Clustered Poisson uncertainties: the independent unit is one event in one bin."""
from collections import defaultdict
import math

import numpy as np


def compare_selections(values, bins, before, after, *, weights=None, event_keys=None, signed=False):
    """Fixed edges, last edge included. Gained/lost count event membership changes."""
    x, edges = np.asarray(values), np.asarray(bins, dtype=float)
    if x.ndim != 1 or edges.ndim != 1 or len(edges)<2 or not np.isfinite(edges).all() or not (np.diff(edges)>0).all():
        raise ValueError('expected a vector and strictly increasing finite edges')
    a, b = np.asarray(before), np.asarray(after)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if a.shape != x.shape or b.shape != x.shape or a.dtype != bool or b.dtype != bool or w.shape != x.shape:
        raise ValueError('expected one weight and two boolean masks per row')
    if not np.isfinite(w[a|b]).all(): raise ValueError('nonfinite diagnostic weight')
    keys = range(len(x)) if event_keys is None else event_keys
    if len(keys) != len(x): raise ValueError('event keys do not match rows')
    index = np.searchsorted(edges, x, side='right')-1
    index[x == edges[-1]] = len(edges)-2
    index[~np.isfinite(x)] = len(edges)
    signed_bins = set(index[(a|b) & (w < 0)])
    nonnested_bins = set(index[b & ~a])
    grouped = defaultdict(lambda: (defaultdict(list), defaultdict(list)))
    for i in np.flatnonzero(a|b):
        key = keys[i]
        if isinstance(key, (list, np.ndarray)): key = tuple(key)
        left, right = grouped[index[i]]
        if a[i]: left[key].append(w[i])
        if b[i]: right[key].append(w[i])

    def totals(events):
        return dict(entries=sum(map(len, events.values())), unique_events=len(events),
                    sumw=math.fsum(map(math.fsum, events.values())),
                    sumw2=math.fsum(math.fsum(v)**2 for v in events.values()))

    def pair(j):
        left, right = grouped[j]
        first, last = totals(left), totals(right)
        lost, gained = left.keys()-right.keys(), right.keys()-left.keys()
        events = left.keys() | right.keys()
        joined = [(math.fsum(left.get(k,())), math.fsum(right.get(k,()))) for k in events]
        variance = math.fsum((v-u)**2 for u,v in joined)
        signed_bin = signed or j in signed_bins
        nested = j not in nonnested_bins
        denominator = first['sumw']
        ratio = error = None
        if denominator > 0 and not signed_bin and nested:
            ratio = last['sumw']/denominator
            error = math.sqrt(math.fsum((v-ratio*u)**2 for u,v in joined))/denominator
        return dict(before=first, after=last, gained=totals({k:right[k] for k in gained}),
                    lost=totals({k:left[k] for k in lost}), delta=last['sumw']-denominator,
                    paired_variance=variance, zero_denominator=denominator==0, signed=signed_bin,
                    nested=nested, retention=ratio, retention_error=error)
    n = len(edges)-1
    return dict(edges=edges.tolist(), bins=[pair(i) for i in range(n)],
                underflow=pair(-1), overflow=pair(n), invalid=pair(n+1))


def joint_efficiency(axes, values, definitions, before, selected, weights, groups, signed):
    """Sparse grid, using the same clustered uncertainties as the 1D summaries."""
    indices = []
    inside = before.copy()
    for axis in axes:
        x = values[axis]
        edges = np.asarray(definitions[axis]['bins'], dtype=float)
        index = np.searchsorted(edges, x, side='right') - 1
        index[x == edges[-1]] = len(edges)-2
        inside &= np.isfinite(x) & (index >= 0) & (index < len(edges)-1)
        indices.append(index)
    coords, inverse = np.unique(np.column_stack(indices)[inside], axis=0, return_inverse=True)
    cells = []
    average = deviation = None
    if len(coords):
        stats = compare_selections(inverse.reshape(-1), np.arange(len(coords)+1),
                                   np.ones(inside.sum(),bool), selected[inside], weights=weights[inside],
                                   event_keys=groups[inside], signed=signed)
        total = math.fsum(weights[inside])
        if not signed and total > 0:
            average = math.fsum(weights[inside & selected]) / total
        for coord, cell in zip(coords.tolist(), stats['bins']):
            cells.append(dict(index=coord, before=cell['before'], after=cell['after'],
                              efficiency=cell['retention'], error=cell['retention_error']))
        if average:
            deviation = max(abs(c['efficiency']/average - 1) for c in cells if c['efficiency'] is not None)
    return dict(axes=axes, cells=cells, outside=int((before & ~inside).sum()),
                efficiency=average, max_relative_deviation=deviation)


def weighted_histogram(values, bins, *, weights=None, event_keys=None):
    mask = np.ones(len(values), dtype=bool)
    report = compare_selections(values, bins, mask, mask, weights=weights, event_keys=event_keys)
    return dict(edges=report['edges'], bins=[r['before'] for r in report['bins']],
                **{key:report[key]['before'] for key in ('underflow','overflow','invalid')})


def evaluate_weights(signal, scores, selected, weights, groups, *, bootstrap_reps=0,
                     seed=0, expected_yields=None, baseline=None, signed_names=()):
    """Evaluate fixed candidate selections with event-clustered statistics.

    Histogram bins partition distinct scores into at most ten ordered groups.
    Bootstrap intervals are 95% percentile intervals from shared event resamples.
    Expected yields are pre-selection physical signal and background yields.
    """
    from sklearn.metrics import auc, roc_curve

    signal, selected = np.asarray(signal), np.asarray(selected)
    scores, groups = np.asarray(scores), np.asarray(groups)
    score_dtype = scores.dtype if scores.dtype.kind == 'f' else np.dtype(float)
    scores = np.asarray(scores, dtype=float)
    if (signal.ndim != 1 or signal.dtype != bool or selected.shape != signal.shape
            or selected.dtype != bool or scores.shape != signal.shape
            or not np.isfinite(scores).all() or groups.shape != signal.shape
            or not np.issubdtype(groups.dtype, np.integer)):
        raise ValueError('expected aligned boolean masks, finite scores and integer groups')
    n = len(signal)
    ngroups = int(groups.max()) + 1 if n else 0
    if n and (groups.min() != 0 or len(np.unique(groups)) != ngroups):
        raise ValueError('groups must be dense event ids starting at zero')
    if isinstance(bootstrap_reps, bool) or not isinstance(bootstrap_reps, (int, np.integer)) or bootstrap_reps < 0:
        raise ValueError('bootstrap_reps must be a nonnegative integer')
    if expected_yields is not None:
        if (not isinstance(expected_yields, dict) or set(expected_yields) != {'signal', 'background'}
                or any(not np.isfinite(v) or v < 0 for v in expected_yields.values())):
            raise ValueError('expected_yields must contain finite nonnegative signal and background yields')
    vectors = {}
    for name, values in weights.items():
        w = np.asarray(values, dtype=float)
        if not isinstance(name, str) or w.shape != signal.shape or not np.isfinite(w).all():
            raise ValueError('weights must map names to aligned finite vectors')
        vectors[name] = w

    def stats(w, mask, collect=None):
        v = w[mask]
        ids = groups[mask]
        event = np.bincount(ids, weights=v, minlength=ngroups)
        if (v < 0).any():
            # Signed cancellations must survive both event aggregation and resampling.
            mixed = np.intersect1d(ids[v < 0], ids[v > 0])
            if len(mixed):
                rows = np.flatnonzero(np.isin(ids, mixed))
                rows = rows[np.argsort(ids[rows])]
                for chunk in np.split(rows, np.flatnonzero(np.diff(ids[rows]))+1):
                    event[ids[chunk[0]]] = math.fsum(v[chunk])
        if collect is not None:
            collect.append(event)
        total, sumw2 = math.fsum(v), float(event @ event)
        pos, neg = math.fsum(v[v > 0]), math.fsum(v[v < 0])
        absolute = pos - neg
        return dict(entries=int(mask.sum()), sumw=total, sumw2=sumw2,
                    neff=total * total / sumw2 if sumw2 > 0 else None,
                    positive_sumw=pos, negative_sumw=neg,
                    negative_entries=int((v < 0).sum()),
                    cancellation=1 - abs(total) / absolute if absolute > 0 else None)

    def ratio(a, b):
        return float(a / b) if b > 0 else None

    def metrics(totals):
        sb, sa, bb, ba = totals[:4]
        se, be = ratio(sa, sb), ratio(ba, bb)
        purity = ratio(sa, sa + ba)
        significance = None
        if expected_yields is not None and se is not None and be is not None:
            s, b = expected_yields['signal'] * se, expected_yields['background'] * be
            if s + b > 0:
                significance = float(s / np.sqrt(s + b))
        return dict(signal_efficiency=se, background_efficiency=be, purity=purity,
                    significance=significance)

    masks = (signal, signal & selected, ~signal, ~signal & selected)
    if baseline is not None:
        baseline = np.asarray(baseline)
        if baseline.dtype != bool or baseline.shape != signal.shape:
            raise ValueError('baseline must be an aligned boolean selection')
    distinct = np.unique(scores)
    score_groups = np.array_split(distinct, min(10, len(distinct))) if n else []
    reports, event_totals = {}, {}
    for name, w in vectors.items():
        signed = name in signed_names or bool((w < 0).any())
        contributions = [] if bootstrap_reps else None
        totals = [stats(w, mask, contributions) for mask in masks]
        report = dict(signed=signed, yields={
            'signal': {'before': totals[0], 'after': totals[1]},
            'background': {'before': totals[2], 'after': totals[3]}},
            histogram=[], roc=None, auc=None, signal_efficiency=None,
            background_efficiency=None, purity=None, significance=None, bootstrap=None)
        if baseline is not None:
            delta = w * (selected.astype(int) - baseline.astype(int))
            report['delta'] = {key: stats(delta, mask, contributions)
                               for key, mask in [('signal', signal), ('background', ~signal)]}
        for values in score_groups:
            in_bin = (scores >= values[0]) & (scores <= values[-1])
            report['histogram'].append(dict(score_min=float(values[0]), score_max=float(values[-1]),
                signal={'before': stats(w, in_bin & masks[0]), 'after': stats(w, in_bin & masks[1])},
                background={'before': stats(w, in_bin & masks[2]), 'after': stats(w, in_bin & masks[3])}))
        if not signed:
            report.update(metrics([item['sumw'] for item in totals]))
            if totals[0]['sumw'] > 0 and totals[2]['sumw'] > 0:
                fpr, tpr, thresholds = roc_curve(signal, scores, sample_weight=w, drop_intermediate=False)
                # Keep the no-pass origin even if the highest score is tied.
                cuts = thresholds.tolist()
                cuts[0] = (float(np.nextafter(scores.max(), np.inf, dtype=score_dtype))
                           if scores.max() < np.finfo(score_dtype).max else None)
                report['roc'] = dict(thresholds=cuts, fpr=fpr.tolist(), tpr=tpr.tolist())
                report['auc'] = float(auc(fpr, tpr))
        reports[name] = report
        if bootstrap_reps:
            event_totals[name] = np.column_stack(contributions)

    if bootstrap_reps:
        rng = np.random.default_rng(seed)
        samples = {name: [] for name in vectors}
        for _ in range(bootstrap_reps):
            counts = np.bincount(rng.integers(ngroups, size=ngroups), minlength=ngroups) if ngroups else np.zeros(0)
            for name, events in event_totals.items():
                if reports[name]['signed']:
                    totals = [math.fsum(counts * column) for column in events.T]
                else:
                    totals = counts @ events
                row = dict(zip(('signal_before', 'signal_after', 'background_before', 'background_after',
                                'delta_signal', 'delta_background'), totals))
                if not reports[name]['signed']:
                    row.update(metrics(totals))
                samples[name].append(row)
        for name, rows in samples.items():
            intervals = {}
            for key in rows[0]:
                values = np.asarray([r[key] for r in rows if r[key] is not None and np.isfinite(r[key])])
                intervals[key] = dict(interval=np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None,
                                      valid=int(len(values)))
            reports[name]['bootstrap'] = dict(reps=bootstrap_reps, intervals=intervals)

    return reports
