"""Binary classifier diagnostics for arbitrary named features and regions."""
import csv
from itertools import combinations
import json
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import beta, ks_2samp, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def save_table(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finish(fig, path, note):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc='upper left', bbox_to_anchor=(1, 1), framealpha=.85, fontsize=8)
    fig.supxlabel(note, fontsize=8)
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=300)
    plt.close(fig)


def ks(a, b):
    if not len(a) or not len(b):
        return {'ks': None, 'p_value': None}
    result = ks_2samp(a, b)
    return {'ks': float(result.statistic), 'p_value': float(result.pvalue)}


def roc_diagnostics(directory, y, folds, predictions, histories, note):
    grid = np.linspace(0, 1, 201)
    curves, rows = [], []
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for k, score in enumerate(predictions):
        val = folds == k
        train = (folds >= 0) & ~val
        fpr, tpr, _ = roc_curve(y[val], score[val])
        curves.append(np.interp(grid, fpr, tpr))
        record = {'fold': k, 'auc': float(roc_auc_score(y[val], score[val])),
                  'train_auc': float(roc_auc_score(y[train], score[train])),
                  'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'classes': {}}
        ax.plot(fpr, tpr, lw=1, label=f"Fold {k}: {record['auc']:.3f}")
        panel, axes = plt.subplots(1, 3, figsize=(15, 3.8), constrained_layout=True)
        for cls in (0, 1):
            a, b = score[train & (y == cls)], score[val & (y == cls)]
            stats = ks(a, b)
            for sample, name in ((a, 'Training'), (b, 'Held out')):
                counts, edges = np.histogram(sample, bins=25, range=(0, 1))
                stats[name] = (counts / len(sample)).tolist()
                axes[cls].stairs(stats[name], edges, label=name)
            stats['edges'] = edges.tolist()
            record['classes'][str(cls)] = stats
            axes[cls].set(title=f"Class {cls}: KS {stats['ks']:.3f}, p {stats['p_value']:.3g}",
                          xlabel='Score', ylabel='Fraction per bin')
        for key, label in [('train_loss', 'Training'), ('val_loss', 'Held out')]:
            axes[2].plot([h['epoch'] for h in histories[k]], [h[key] for h in histories[k]], 'o-', label=label)
        axes[2].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
        axes[2].set(title=f'Fold {k}', xlabel='Epoch', ylabel='Loss')
        _finish(panel, directory/f'overtraining_{k}', note)
        rows.append(record)
    mean, std = np.mean(curves, axis=0), np.std(curves, axis=0)
    ax.plot(grid, mean, color='black', label='Mean')
    ax.fill_between(grid, np.maximum(0, mean-std), np.minimum(1, mean+std), alpha=.2, label='1 SD')
    ax.plot([0, 1], [0, 1], '--', color='gray')
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Held-out ROC by fold')
    _finish(fig, directory/'roc', note)
    auc = [row['auc'] for row in rows]
    return {'folds': rows, 'mean_auc': float(np.mean(auc)), 'std_auc': float(np.std(auc)),
            'fpr': grid.tolist(), 'mean_tpr': mean.tolist(), 'std_tpr': std.tolist()}


def sculpting(values, score, thresholds, bins):
    finite = np.isfinite(values) & np.isfinite(score)
    x, s = values[finite], score[finite]
    total, edges = np.histogram(x, bins=bins)
    rows = []
    for threshold in thresholds:
        kept = x[s >= threshold]
        passed = np.histogram(kept, bins=edges)[0]
        rate = passed / np.maximum(total, 1)
        fraction = len(kept) / max(1, len(x))
        lo = np.where(passed == 0, 0, beta.ppf(.15865, passed, total-passed+1))
        hi = np.where(passed == total, 1, beta.ppf(.84135, passed+1, total-passed))
        rows.append({'threshold': float(threshold), 'passed': passed.tolist(), 'fraction': fraction,
                     'retention': rate.tolist(), 'low': lo.tolist(), 'high': hi.tolist(),
                     'jsd': float(jensenshannon(total, passed, base=2)**2) if fraction else None,
                     'ks': ks(x, kept)['ks'], 'max_relative_deviation':
                     float(np.max(np.abs(rate[total > 0]/fraction-1))) if fraction else None})
    return {'edges': edges.tolist(), 'total': total.tolist(), 'cuts': rows}


def plot_sculpting(result, name, path, note):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    total, edges = np.array(result['total']), np.array(result['edges'])
    centers = (edges[1:]+edges[:-1])/2
    axes[0].stairs(total / max(1, total.sum()), edges, label='All', color='black')
    mask = total > 0
    for row in result['cuts']:
        label = f"Score >= {row['threshold']:.4g}"
        passed = np.array(row['passed'])
        axes[0].stairs(passed / max(1, passed.sum()), edges, label=label)
        r = np.array(row['retention'])
        err = np.array([r-row['low'], row['high']-r])
        axes[1].errorbar(centers[mask], r[mask], yerr=err[:, mask], fmt='o-', ms=3, lw=.9, label=label)
    axes[0].set(xlabel=name, ylabel='Fraction per bin', title='Normalized spectra')
    axes[1].set(xlabel=name, ylabel='Pass / total', title='Retention (68.27% exact intervals)', ylim=(-.03, 1.03))
    _finish(fig, path, note)


def distance_correlation(x, y):
    def centered(a):
        distance = np.abs(a[:, None]-a[None, :])
        mean = distance.mean(axis=0)
        return distance - mean[:, None] - mean[None, :] + mean.mean()
    a, b = centered(x), centered(y)
    return float(np.sqrt(max(0., np.mean(a*b)) / np.sqrt(np.mean(a*a)*np.mean(b*b))))


def correlations(x, mask, names, protected, threshold=.2, dcor_threshold=.15):
    rows = []
    for key, values in protected.items():
        for i, name in enumerate(names):
            good = mask[:, i] & np.isfinite(values) & np.isfinite(x[:, i])
            a, b = x[good, i].astype(float), values[good].astype(float)
            row = dict(feature=name, protected=key, n=len(a), pearson=None, spearman=None, dcor=None,
                       dcor_n=0, maximum=None, warning=False)
            if len(a) > 1 and np.ptp(a) and np.ptp(b):
                # Bound quadratic memory; rank and linear coefficients use all valid pairs.
                idx = np.random.default_rng(0).choice(len(a), min(1024, len(a)), replace=False)
                p, s = float(pearsonr(a, b).statistic), float(spearmanr(a, b).statistic)
                d = distance_correlation(a[idx], b[idx]) if np.ptp(a[idx]) and np.ptp(b[idx]) else None
                row.update(pearson=p, spearman=s, dcor=d, dcor_n=len(idx), maximum=max(abs(p), abs(s), d or 0.),
                           warning=max(abs(p), abs(s)) > threshold or (d is not None and d > dcor_threshold))
            rows.append(row)
    return sorted(rows, key=lambda row: -row['maximum'] if row['maximum'] is not None else 1)


def plot_correlations(rows, directory, note):
    save_table(directory/'correlations.csv', rows)
    save_json(directory/'correlations.json', rows)
    for offset in range(0, len(rows), 24):
        group = rows[offset:offset+24]
        fig, ax = plt.subplots(figsize=(9, max(3, len(group)*.38+1.8)), constrained_layout=True)
        y = np.arange(len(group))
        for delta, key in zip((-.24, 0, .24), ('pearson', 'spearman', 'dcor')):
            ax.barh(y + delta, [r[key] if r[key] is not None else np.nan for r in group], .23, label=key)
        ax.set_yticks(y, [f"{r['feature']} / {r['protected']}" for r in group])
        ax.invert_yaxis()
        ax.set(xlim=(-1, 1), xlabel='Correlation', title='Valid feature / protected-variable pairs')
        _finish(fig, directory/('correlations' if not offset else f'correlations_{offset}'), note)


def compare_regions(regions, score, protected, thresholds, bins):
    stats, pairs = {}, []
    for name, selected in regions.items():
        s = score[selected]
        stats[name] = {'n': len(s), 'mean': float(s.mean()) if len(s) else None,
                       'std': float(s.std()) if len(s) else None,
                       'sculpting': {k: sculpting(v[selected], s, thresholds, bins) for k, v in protected.items()}}
    for first, second in combinations(regions, 2):
        a, b = score[regions[first]], score[regions[second]]
        auc = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]) if len(a) and len(b) else None
        pairs.append(dict(first=first, second=second, **ks(a, b), auc=auc,
                          separation_auc=max(auc, 1-auc) if auc is not None else None))
    return {'regions': stats, 'pairs': pairs}
