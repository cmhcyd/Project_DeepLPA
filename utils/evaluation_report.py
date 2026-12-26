"""Write a self-contained evaluation report without importing training code."""
import csv
import json
import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection


def _number(value):
    return '--' if value is None else f'{value:.3g}'


def _csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _figure(key, pairs):
    signed = any(row['signed'] for row, _ in pairs)
    # Grow the page rather than compressing or silently dropping selections.
    labels = [textwrap.fill(str(row['selection']), width=30, break_long_words=True)
              for row, _ in pairs]
    lines = sum(label.count('\n') + 1 for label in labels)
    height = max(6.5, 3.6 + lines * .37)
    fig = plt.figure(figsize=(11.7, height), layout='constrained')
    grid = fig.add_gridspec(1, 2, width_ratios=(1, 1.4))
    ax, table_ax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    fig.suptitle(' / '.join(map(str, key)), fontsize=14, fontweight='bold')
    table_ax.axis('off')
    if signed:
        indices = range(1,len(pairs)+1)
        for category,offset,color in [('signal',-.18,'#166b82'),('background',.18,'#c67032')]:
            ax.barh([i+offset for i in indices], [r[category+'_after'] for r,_ in pairs],
                    height=.34,label=category.capitalize(),color=color)
        ax.set(yticks=list(indices), xlabel='Weighted yield', title='Signed weights by selection')
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.15)
        ax.legend(frameon=False)
    else:
        ax.plot([0, 1], [0, 1], color='0.8', linestyle='--', linewidth=.8)
        for index, (row, detail) in enumerate(pairs, 1):
            roc = detail.get('roc') if row['kind'] == 'model' else None
            if roc is not None:
                line, = ax.plot(roc['fpr'], roc['tpr'], linewidth=1.5, label=f'{index}. {row["selection"]}')
                if row['background_efficiency'] is not None and row['signal_efficiency'] is not None:
                    ax.scatter(row['background_efficiency'], row['signal_efficiency'],
                               color=line.get_color(), s=30, zorder=3)
                    ax.annotate(str(index), (row['background_efficiency'], row['signal_efficiency']),
                                xytext=(3, 3), textcoords='offset points', fontsize=7)
            elif row['kind'] != 'preselection' and row['background_efficiency'] is not None and row['signal_efficiency'] is not None:
                ax.scatter(row['background_efficiency'], row['signal_efficiency'],
                           marker='x', s=35, color='#a34836')
                ax.annotate(str(index), (row['background_efficiency'], row['signal_efficiency']),
                            xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.set(xlabel='Background efficiency', ylabel='Signal efficiency',
               xlim=(0, 1.02), ylim=(0, 1.02), title='Selection performance')
        ax.grid(alpha=.15)
        if 0 < len(ax.get_legend_handles_labels()[0]) <= 6:
            ax.legend(loc='lower right', fontsize=8, frameon=False)
    cells = []
    for index, ((row, _), label) in enumerate(zip(pairs, labels), 1):
        cells.append([f'{index}. {label}',
                      f"{_number(row['signal_after'])} ± {_number(math.sqrt(row['signal_sumw2']))}",
                      f"{_number(row['background_after'])} ± {_number(math.sqrt(row['background_sumw2']))}"])
        if not signed:
            cells[-1].append(_number(row['auc']) if row['kind'] == 'model' else '--')
    headers = ['Selection', 'Signal yield', 'Background yield'] + ([] if signed else ['AUC'])
    widths = [.44, .28, .28] if signed else [.38, .25, .25, .12]
    if not cells:
        table_ax.text(.5, .5, 'No selections', ha='center', va='center')
        return fig
    table = table_ax.table(cellText=cells, colLabels=headers,
                           cellLoc='left', colLoc='left', loc='center', colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    for (row_index, _), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        if row_index == 0:
            cell.set_facecolor('#dce7ed')
            cell.set_text_props(weight='bold')
        elif row_index % 2 == 0:
            cell.set_facecolor('#f2f5f6')
        if row_index:
            cell.set_height(cell.get_height() * (labels[row_index - 1].count('\n') + 1))
    table_ax.set_title('Selected sample weights ± statistical uncertainty', fontsize=10, pad=12)
    return fig


def _efficiency_map(title, summaries, definitions):
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.6), layout='constrained')
    fig.suptitle(title, fontweight='bold')
    for ax, category in zip(axes, ('signal','background')):
        stats = summaries[category]
        x, y = stats['axes']
        xe, ye = definitions[x]['bins'], definitions[y]['bins']
        polygons, values = [], []
        for cell in stats['cells']:
            if cell['efficiency'] is None:
                continue
            i, j = cell['index']
            polygons.append([(xe[i],ye[j]),(xe[i+1],ye[j]),(xe[i+1],ye[j+1]),(xe[i],ye[j+1])])
            values.append(cell['efficiency'])
        mesh = PolyCollection(polygons, array=values, cmap='viridis', clim=(0,1))
        ax.add_collection(mesh)
        ax.set(xlim=(xe[0],xe[-1]), ylim=(ye[0],ye[-1]), xlabel=x, ylabel=y,
               title=f"{category.capitalize()}   |   mean {_number(stats['efficiency'])}   |   "
                     f"max relative deviation {_number(stats['max_relative_deviation'])}")
    fig.colorbar(mesh, ax=axes, label='Selection efficiency')
    fig.supxlabel('White: no positive denominator. Deviations are descriptive, not significance estimates.',
                  fontsize=9)
    return fig


def _probe_figure(sample, rows):
    fig, ax = plt.subplots(figsize=(10,max(3.5,1.8+.45*len(rows))),layout='constrained')
    ax.axvline(.5,color='0.55',ls='--',lw=1)
    labels = set()
    for i,row in enumerate(rows):
        for key,offset,color,label in [('mean_fold_auc',-.12,'#b36d26','Development fold mean'),
                                       ('auc',.12,'#116779','Held-out ensemble')]:
            value = row[key]
            if value is not None:
                if key=='auc' and row.get('ci95_low') is not None:
                    ax.hlines(i+offset,row['ci95_low'],row['ci95_high'],color=color,lw=2)
                ax.scatter(value,i+offset,color=color,label=label if label not in labels else None)
                labels.add(label)
                text = f'{value:.3f}'
                if key=='auc' and row.get('permutation_p') is not None:
                    text += f"   p={row['permutation_p']:.3g}"
                edge = row.get('ci95_high' if value<=.8 else 'ci95_low') if key=='auc' else None
                ax.annotate(text,(value if edge is None else edge,i+offset),xytext=(-8,0) if value>.8 else (8,0),
                            textcoords='offset points',ha='right' if value>.8 else 'left',va='center',fontsize=8)
        if row['reason']:
            ax.text(.01,i+.12,row['reason'],fontsize=8,va='center')
    caption = 'Pass / fail AUC   |   dashed line: chance'
    if any(r.get('ci95_low') is not None for r in rows):
        caption += '   |   bars: 95% event bootstrap'
    if any(r.get('permutation_p') is not None for r in rows):
        caption += '   |   p: two-sided, unadjusted'
    ax.set(yticks=range(len(rows)),yticklabels=[r['selection']+' / '+r['category'] for r in rows],
           xlim=(-.015,1.015),ylim=(len(rows)-.5,-.5),xlabel=caption,
           title=sample+'   /   Selection dependence on physics coordinates')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    return fig


def write_report(directory, report):
    """Write strict JSON, complete CSV tables, and grouped PDF/PNG summaries."""
    directory = Path(directory)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    rows, details = report['rows'], report['details']
    if len(rows) != len(details):
        raise ValueError('rows and details must correspond one-to-one')
    (directory / 'report.json').write_text(encoded, encoding='utf-8')
    columns = list(dict.fromkeys(key for row in rows for key in row))
    _csv(directory / 'cutflow.csv', rows, columns)
    scans = []
    for model, point in report['working_points'].items():
        scan = point['scan']
        keys = tuple(scan)
        if len({len(scan[key]) for key in keys}) != 1:
            raise ValueError(f'inconsistent scan lengths for {model}')
        scans.extend(dict(model=model, objective=point['objective'], **dict(zip(keys, values)))
                     for values in zip(*(scan[key] for key in keys)))
    _csv(directory / 'scan.csv', scans,
         ['model', 'objective', 'threshold', 'signal_efficiency', 'background_efficiency', 'value',
          'background_neff'])
    groups = {}
    for row, detail in zip(rows, details):
        groups.setdefault(tuple(row[key] for key in ('sample', 'region', 'weight')), []).append((row, detail))
    if not groups:
        groups[('No evaluation rows', '', '')] = []
    preview = next((key for key, pairs in groups.items() if not any(row['signed'] for row, _ in pairs)),
                   next(iter(groups)))
    with PdfPages(directory / 'report.pdf') as pdf:
        if 'shape_probe' in report:
            probe = report['shape_probe']
            means = {(r['selection'],r['category']):r['mean_fold_auc'] for r in probe['development']}
            table = []
            for sample, results in probe['samples'].items():
                entries = [dict(sample=sample,**r,mean_fold_auc=means[r['selection'],r['category']]) for r in results]
                fig = _probe_figure(sample,entries)
                pdf.savefig(fig)
                if not table:
                    fig.savefig(directory/'shape_probe.png',dpi=150)
                plt.close(fig)
                table.extend(entries)
            _csv(directory/'shape_probe.csv',table,list(dict.fromkeys(k for row in table for k in row)))
        for key, pairs in groups.items():
            fig = _figure(key, pairs)
            pdf.savefig(fig)
            if key == preview:
                fig.savefig(directory / 'report.png', dpi=150)
            plt.close(fig)
            for row, detail in pairs:
                if row['signed'] or row['kind']=='preselection':
                    continue
                for name, summaries in detail.get('joint',{}).items():
                    if len(summaries['signal']['axes']) == 2:
                        title = ' / '.join((*key, row['selection'], name))
                        fig = _efficiency_map(title, summaries, report['config']['observables'])
                        pdf.savefig(fig)
                        plt.close(fig)
