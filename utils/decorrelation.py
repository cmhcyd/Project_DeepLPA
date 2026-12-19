"""Differentiable distance correlation, sparse bin weights and conditional ranks."""
import json
from pathlib import Path

import numpy as np
import torch


def disco_loss(scores, protected, *, max_samples=512, generator=None, eps=1e-12):
    if scores.ndim not in (1, 2) or scores.numel() != len(scores) or protected.ndim not in (1, 2) or len(scores) != len(protected):
        raise ValueError('expected one score and a protected vector per row')
    x = scores.reshape(-1, 1)
    y = protected[:, None] if protected.ndim == 1 else protected
    valid = torch.isfinite(x[:, 0]) & torch.isfinite(y).all(1)
    x, y = x[valid], y[valid]
    if len(x) > max_samples:
        device = generator.device if generator is not None else x.device
        idx = torch.randperm(len(x), generator=generator, device=device)[:max_samples].to(x.device)
        x, y = x[idx], y[idx]
    if len(x) < 4:
        return x[:0].sum() + y[:0].sum()

    def centered(z):
        z = z.double()
        distance = torch.cdist(z, z, compute_mode='donot_use_mm_for_euclid_dist')
        mean = distance.mean(0)
        return distance - mean[:, None] - mean[None, :] + mean.mean()

    a, b = centered(x), centered(y)
    norm = (a.square().mean() * b.square().mean()).clamp_min(eps**2).sqrt()
    return ((a*b).mean() / norm).clamp(0., 1.).to(scores.dtype)


def _matrix(values):
    x = np.asarray(values, dtype=float)
    if x.ndim not in (1, 2):
        raise ValueError('protected must be a vector or matrix')
    return x[:, None] if x.ndim == 1 else x


def _edges(x, bins):
    if type(bins) is not int or bins < 1:
        raise ValueError('bins must be a positive integer')
    return np.linspace(x.min(0), x.max(0), bins+1).T


def _cells(x, edges):
    if x.shape[1] != len(edges):
        raise ValueError('protected dimensions differ from fitted grid')
    return np.column_stack([np.searchsorted(e[1:-1], col, side='right') for e, col in zip(edges, x.T)])


def compute_protected_bin_weights(protected, labels, *, bins=10, mode='match_mixture_0', max_weight=10.):
    x, y = _matrix(protected), np.asarray(labels)
    if y.shape != (len(x),) or set(y.tolist()) != {0, 1}:
        raise ValueError('weights require both binary classes')
    if mode not in ('match_mixture_0', 'uniform_within_mixture') or not np.isfinite(max_weight) or max_weight < 1:
        raise ValueError('invalid weighting mode or cap')
    good = np.isfinite(x).all(1)
    if set(y[good].tolist()) != {0, 1}:
        raise ValueError('both classes need finite protected values')
    edges = _edges(x[good], bins)
    cells, ids = np.unique(_cells(x[good], edges), axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    counts = np.stack([np.bincount(ids[y[good] == c], minlength=len(cells)) for c in (0, 1)])
    weights = np.ones(len(x))
    for c in ((1,) if mode == 'match_mixture_0' else (0, 1)):
        occupied = counts[c] > 0
        target = counts[0, occupied] if mode == 'match_mixture_0' else np.ones(occupied.sum())
        ratios = np.ones(len(cells))
        ratios[occupied] = np.maximum(target, 1e-8) / counts[c, occupied]
        raw = ratios[ids[y[good] == c]]
        # Solve mean(min(scale*w, cap)) = 1 without violating the cap.
        lo, hi = 0., 1./raw.min()
        for _ in range(60):
            mid = (lo+hi)/2
            if np.minimum(mid*raw, max_weight).mean() < 1:
                lo = mid
            else:
                hi = mid
        weights[good & (y == c)] = np.minimum(hi*raw, max_weight)
    return weights, dict(edges=edges.tolist(), cells=cells.tolist(), counts=counts.tolist(),
                         invalid=int((~good).sum()), mode=mode, max_weight=max_weight)


class ConditionalQuantileCalibrator:
    def __init__(self, bins=10, min_bin_count=20):
        if type(min_bin_count) is not int or min_bin_count < 1:
            raise ValueError('min_bin_count must be positive')
        self.bins = bins
        self.min_bin_count = min_bin_count
        self._reset_masks(0)

    def _reset_masks(self, n):
        self.invalid_mask = np.zeros(n, dtype=bool)
        self.out_of_support_mask = np.zeros(n, dtype=bool)
        self.fallback_mask = np.zeros(n, dtype=bool)
        self.invalid_count = self.out_of_support_count = self.fallback_count = 0

    def fit(self, scores, protected):
        s, x = np.asarray(scores), _matrix(protected)
        if s.shape != (len(x),):
            raise ValueError('reference scores must match protected rows')
        good = np.isfinite(s) & np.isfinite(x).all(1)
        if not good.any():
            raise ValueError('no valid calibration reference')
        self.edges = _edges(x[good], self.bins)
        self.global_scores = np.sort(s[good])
        groups = {}
        for cell, value in zip(_cells(x[good], self.edges), s[good]):
            groups.setdefault(tuple(cell), []).append(value)
        self.reference = {k: np.sort(v) for k, v in groups.items()}
        self._reset_masks(0)
        return self

    def transform(self, scores, protected):
        s, x = np.asarray(scores), _matrix(protected)
        if s.shape != (len(x),) or not np.isfinite(s).all():
            raise ValueError('expected finite scores matching protected rows')
        result = np.empty(len(x), dtype=np.float32)
        valid = np.isfinite(x).all(1)
        cells = _cells(x, self.edges)
        self._reset_masks(len(x))
        self.invalid_mask = ~valid
        self.out_of_support_mask = valid & ((x < self.edges[:, 0]) | (x > self.edges[:, -1])).any(1)
        self.invalid_count = int(self.invalid_mask.sum())
        self.out_of_support_count = int(self.out_of_support_mask.sum())
        for i, cell in enumerate(cells):
            ref = self.reference.get(tuple(cell), ())
            if not valid[i] or len(ref) < self.min_bin_count:
                ref = self.global_scores
                self.fallback_mask[i] = True
                self.fallback_count += 1
            result[i] = np.searchsorted(ref, s[i], side='right') / len(ref)
        return result

    def save(self, path):
        values = list(self.reference.values())
        np.savez(path, edges=self.edges, min_bin_count=self.min_bin_count, global_scores=self.global_scores,
                 cells=np.array(list(self.reference)), lengths=np.array(list(map(len, values))),
                 sorted_scores=np.concatenate(values), fallback_count=self.fallback_count,
                 invalid_mask=self.invalid_mask, out_of_support_mask=self.out_of_support_mask,
                 fallback_mask=self.fallback_mask)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            obj = cls(data['edges'].shape[1]-1, int(data['min_bin_count']))
            obj.edges = data['edges']
            obj.global_scores = data['global_scores']
            groups = np.split(data['sorted_scores'], np.cumsum(data['lengths'])[:-1])
            obj.reference = {tuple(cell): group for cell, group in zip(data['cells'], groups)}
            obj.fallback_count = int(data['fallback_count'])
            if 'fallback_mask' in data:
                obj.fallback_mask = data['fallback_mask']
                obj.invalid_mask = data['invalid_mask']
                obj.out_of_support_mask = data['out_of_support_mask']
                obj.invalid_count = int(obj.invalid_mask.sum())
                obj.out_of_support_count = int(obj.out_of_support_mask.sum())
            return obj


def compare_decorrelation_runs(run_specs, output_dir):
    """Compare named run directories or in-memory diagnostic reports."""
    from matplotlib import pyplot as plt
    from .physics_diagnostics import save_json, save_table
    output = Path(output_dir)
    rows = []
    for name, source in dict(run_specs).items():
        report = source if isinstance(source, dict) else json.loads((Path(source)/'diagnostics/diagnostics_summary.json').read_text())
        for variant in ('raw', 'calibrated'):
            if variant == 'calibrated' and variant not in report:
                continue
            entry = report.get('oof', report) if variant == 'raw' else report[variant].get('oof', report[variant])
            for key, shape in entry['sculpting'].items():
                for cut in shape['cuts']:
                    rows.append(dict(run=name, variant=variant, protected=key, auc=entry['oof_auc'],
                                     **{k: cut[k] for k in ('threshold','fraction','jsd','ks','max_relative_deviation')}))
    if not any(row['jsd'] is not None for row in rows):
        raise ValueError('comparison needs nonempty cuts on a protected variable')
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/'comparison_summary.json', {'rows': rows})
    save_table(output/'comparison_table.csv', rows)
    groups = list(dict.fromkeys((r['run'], r['variant'], r['protected']) for r in rows))
    fig, ax = plt.subplots(figsize=(9, max(4.5, .27*len(groups)+1)), constrained_layout=True)
    jsd = [r['jsd'] for r in rows if r['jsd'] is not None]
    positive = [v for v in jsd if v > 0]
    xlabel = 'Jensen-Shannon divergence (bits)'
    if positive and max(positive) / min(positive) >= 10:
        if min(jsd) > 0:
            ax.set_xscale('log')
            xlabel += ' - log scale'
        else:
            ax.set_xscale('symlog', linthresh=min(positive) * .5)
            xlabel += ' - symlog scale'
    ax.set_axisbelow(True)
    ax.grid(True, alpha=.25, linestyle=':')
    for name, variant, key in groups:
        points = [r for r in rows if (r['run'], r['variant'], r['protected']) == (name, variant, key) and r['jsd'] is not None]
        ax.scatter([r['jsd'] for r in points], [r['auc'] for r in points], s=64, edgecolors='white', linewidths=1.,
                   marker='o' if variant == 'raw' else 'D', label=f'{name} / {variant} / {key}')
    ax.set(xlabel=xlabel, ylabel='Out-of-fold AUC', title='Classification vs. sculpting')
    ax.spines[['right','top']].set_visible(False)
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), framealpha=.85, fontsize=9)
    for fmt in ('png','pdf'):
        fig.savefig(output/f'classification_vs_sculpting.{fmt}', dpi=300)
    plt.close(fig)
    return rows
