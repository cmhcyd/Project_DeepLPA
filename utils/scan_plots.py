"""Render a saved DisCo scan without loading ROOT or a trained model."""
import argparse
import json
import math
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


def _number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _interval(point):
    return (point.get('comparison', {}).get('worst', {}).get('bootstrap', {})
            .get('selected', {}).get('ci95'))


def _save(fig, output, name):
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'{name}.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_scan(report, output_dir):
    """Write Pareto and protected-variable KS figures from a scan report."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    points = report.get('points', [])
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .18, 'axes.axisbelow': True}):
        fig, (ax, key) = plt.subplots(1, 2, figsize=(10.8, max(5.4, 1.5 + .23 * len(points))),
                                      gridspec_kw={'width_ratios': [2.1, 1]})
        key.axis('off')
        valid = []
        rows = []
        for index, point in enumerate(points, 1):
            x = point.get('metrics', {}).get('background_retention')
            y = point.get('worst_abs_R_minus_1')
            lam = point.get('lambda_value')
            state = 'frontier' if point.get('pareto') is True else ('dominated' if point.get('pareto') is False else 'unknown')
            baseline = '  baseline' if lam == 0 else ''
            rows.append(f'{index:>2}  λ={lam}   {state}{baseline}')
            if not (_number(x) and _number(y)):
                rows[-1] += '  (missing)'
                continue
            valid.append((index, point, x, y))
            ci = _interval(point)
            if ci is not None and len(ci) == 2 and all(_number(v) for v in ci):
                ax.vlines(x, ci[0], ci[1], color='#657787', lw=1.4, zorder=2)
                ax.plot([x, x], ci, '_', color='#657787', markersize=7, zorder=2)
            color = '#b5472e' if point.get('pareto') is True else '#577083'
            ax.scatter(x, y, s=95 if lam == 0 else 66, marker='D' if lam == 0 else 'o',
                       facecolors=color if point.get('pareto') is True else 'white',
                       edgecolors=color, linewidths=1.6, zorder=4)
        # Labels are separated in display space while the plotted coordinates remain exact.
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        for n, (index, point, x, y) in enumerate(valid):
            angle = n * 2.399963
            radius = 14 + 9 * (n // 8)
            dx, dy = radius * math.cos(angle), radius * math.sin(angle)
            if x < xmin + .12 * (xmax - xmin): dx = abs(dx) + 6
            if x > xmax - .12 * (xmax - xmin): dx = -abs(dx) - 6
            if y < ymin + .12 * (ymax - ymin): dy = abs(dy) + 9
            if y > ymax - .12 * (ymax - ymin): dy = -abs(dy) - 9
            ax.annotate(str(index), (x, y), xytext=(dx, dy),
                        textcoords='offset points', fontsize=8, color='#233646',
                        arrowprops={'arrowstyle': '-', 'color': '#9ba8b0', 'lw': .6})
        if not valid:
            ax.text(.5, .5, 'No defined background retention / Dmax', ha='center', va='center',
                    transform=ax.transAxes, wrap=True, color='#657787')
        ax.set(xlabel='Background retention  (smaller is better)',
               ylabel='Dmax = max |R − 1|  (smaller is better)', title='Selection trade-off')
        key.text(0, 1, 'Scan points', weight='bold', transform=key.transAxes, va='top')
        key.text(0, .93, '\n'.join(rows) if rows else 'No scan points', transform=key.transAxes,
                 va='top', fontsize=9, linespacing=1.5)
        handles = [Line2D([], [], marker='o', ls='', color='#b5472e', label='Pareto frontier'),
                   Line2D([], [], marker='o', ls='', mfc='white', color='#577083', label='Non-frontier / unknown'),
                   Line2D([], [], marker='D', ls='', mfc='none', color='#233646', label='λ=0 baseline (diamond)')]
        ax.legend(handles=handles, loc='best', frameon=False, fontsize=8)
        fig.text(.08, .015, 'Vertical intervals: 95% paired group bootstrap; frozen scores and thresholds (no refit).',
                 fontsize=8, color='#526575')
        fig.tight_layout(rect=(0, .05, 1, 1))
        _save(fig, output, 'pareto')

        variables = list(dict.fromkeys(name for p in points for name in p.get('ks', {})))
        fig, ax = plt.subplots(figsize=(max(8, 4.5 + len(points) * 1.25), max(3.3, 1.6 + len(variables) * 1.05)))
        if variables and points:
            values = [entry.get('statistic') for point in points for entry in point.get('ks', {}).values()]
            values = [v for v in values if _number(v)]
            norm = Normalize(vmin=0, vmax=max(max(values, default=0), .01))
            cmap = plt.get_cmap('viridis')
            for i, name in enumerate(variables):
                for j, point in enumerate(points):
                    entry = point.get('ks', {}).get(name, {})
                    value = entry.get('statistic')
                    count_before, count_after = entry.get('before_count'), entry.get('after_count')
                    count = f'{count_before if count_before is not None else "?"}→{count_after if count_after is not None else "?"}'
                    label = f'{value:.3f}\n{count}' if _number(value) else f'—\n{count}'
                    color = cmap(norm(value)) if _number(value) else '#f1f2f2'
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor='white', lw=2))
                    text_color = 'white' if _number(value) and norm(value) < .5 else '#163b3c'
                    ax.text(j + .5, i + .5, label, ha='center', va='center', fontsize=9, color=text_color)
            ax.set_xlim(0, len(points)); ax.set_ylim(len(variables), 0)
            ax.set_xticks([i + .5 for i in range(len(points))], [f'λ={p.get("lambda_value")}' for p in points])
            ax.set_yticks([i + .5 for i in range(len(variables))], ['\n'.join(textwrap.wrap(v, 30, break_long_words=True)) for v in variables])
            ax.tick_params(length=0)
            ax.grid(False)
            for spine in ax.spines.values(): spine.set_visible(False)
            if values:
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label='KS statistic', pad=.02)
        else:
            ax.text(.5, .5, 'No protected-variable KS results', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
        ax.set_title('Protected-variable KS comparison', pad=14)
        fig.text(.5, .015, 'Cell: KS statistic; valid signal counts before → after selection. — = unavailable.',
                 ha='center', fontsize=8, color='#526575')
        fig.tight_layout(rect=(0, .06, 1, 1))
        _save(fig, output, 'ks_by_variable')
    return [output / f'{name}.{ext}' for name in ('pareto', 'ks_by_variable') for ext in ('png', 'pdf')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan_json')
    parser.add_argument('output_dir')
    args = parser.parse_args()
    plot_scan(json.loads(Path(args.scan_json).read_text()), args.output_dir)


if __name__ == '__main__':
    main()
