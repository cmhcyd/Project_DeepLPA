"""Clustered Poisson uncertainties: the independent unit is one event in one bin."""
from collections import defaultdict
import math

import numpy as np


def compare_selections(values, bins, before, after, *, weights=None, event_keys=None):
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
        chosen = (index==j) & (a|b)
        signed = bool((w[chosen]<0).any())
        nested = not (chosen & b & ~a).any()
        denominator = first['sumw']
        ratio = error = None
        if denominator > 0 and not signed and nested:
            ratio = last['sumw']/denominator
            error = math.sqrt(math.fsum((v-ratio*u)**2 for u,v in joined))/denominator
        return dict(before=first, after=last, gained=totals({k:right[k] for k in gained}),
                    lost=totals({k:left[k] for k in lost}), delta=last['sumw']-denominator,
                    paired_variance=variance, zero_denominator=denominator==0, signed=signed,
                    nested=nested, retention=ratio, retention_error=error)
    n = len(edges)-1
    return dict(edges=edges.tolist(), bins=[pair(i) for i in range(n)],
                underflow=pair(-1), overflow=pair(n), invalid=pair(n+1))


def weighted_histogram(values, bins, *, weights=None, event_keys=None):
    mask = np.ones(len(values), dtype=bool)
    report = compare_selections(values, bins, mask, mask, weights=weights, event_keys=event_keys)
    return dict(edges=report['edges'], bins=[r['before'] for r in report['bins']],
                **{key:report[key]['before'] for key in ('underflow','overflow','invalid')})
