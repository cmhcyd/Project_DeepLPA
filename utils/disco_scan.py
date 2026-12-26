"""Validation-only DisCo scan; each point is a replayable supervised run."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
import uproot

from .expressions import evaluate_selection, selection_variables
from .preprocessing import valid_values
from .selection_comparison import compare_selections
from .supervised import _raw_features, _selection, _sha256, lock_threshold, validate_config, verify_supervised_run


def _columns(cfg, names):
    parts = {name: [] for name in names}
    train, validation = cfg['data']['train'], cfg['data']['validation']
    files = validation if validation else train
    first_id = len(train) if validation else 0
    for file_id, path in enumerate(files, first_id):
        with uproot.open(path) as root:
            tree = root[cfg['tree_name']]
            for name in names:
                if name not in tree:
                    raise ValueError(f'missing scan column {name} in {path}')
                values = tree[name].array(library='np')
                if values.ndim != 1 or values.dtype.kind not in 'iufb':
                    raise ValueError(f'scan column {name} must be scalar numeric')
                parts[name].append((file_id, values))
    for name, chunks in parts.items():
        dtype = np.result_type(*(values.dtype for _, values in chunks))
        if dtype.kind == 'f' and any(values.dtype.kind in 'iu' for _, values in chunks):
            raise ValueError(f'incompatible integer types for scan column {name}')
    return parts


def _aligned_columns(columns, split, mask):
    file_ids, entries = split['file_id'][mask], split['entry'][mask]
    aligned = {}
    for name, chunks in columns.items():
        if not np.isin(file_ids, [file_id for file_id, _ in chunks]).all():
            raise ValueError('validation rows do not match scan inputs')
        dtype = np.result_type(*(values.dtype for _, values in chunks))
        result = np.empty(len(entries), dtype=dtype)
        for file_id, values in chunks:
            rows = file_ids == file_id
            result[rows] = values[entries[rows]]
        aligned[name] = result
    return aligned


def _metrics(y, score, selected, positive):
    signal = y == positive
    def rate(mask):
        return float(selected[mask].mean()) if mask.any() else None
    auc = float(roc_auc_score(signal, score)) if signal.any() and (~signal).any() else None
    return dict(auc=auc, signal_retention=rate(signal), background_retention=rate(~signal))


def _pareto(points):
    for point in points:
        b, s = point['metrics']['background_retention'], point['worst_abs_R_minus_1']
        if b is None or s is None:
            point['pareto'] = None
            continue
        point['pareto'] = not any(
            other['metrics']['background_retention'] is not None
            and other['worst_abs_R_minus_1'] is not None
            and other['metrics']['background_retention'] <= b
            and other['worst_abs_R_minus_1'] <= s
            and (other['metrics']['background_retention'] < b or other['worst_abs_R_minus_1'] < s)
            for other in points)


def _ks(cfg, y, selected, aligned):
    result = {}
    for name in cfg['disco']['protected']:
        values = aligned[name]
        valid = valid_values(values, cfg['missing_sentinels']) & (y == cfg['pos_class'])
        before, after = values[valid], values[valid & selected]
        result[name] = dict(statistic=float(ks_2samp(before, after).statistic) if len(before) and len(after) else None,
                            before_count=len(before), after_count=len(after))
    return result


def _summary(values):
    values = [value for value in values if value is not None]
    return dict(mean=float(np.mean(values)) if values else None,
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None, valid=len(values))


def _seed_summary(seeds, regions, protected):
    names = ('auc', 'signal_retention', 'background_retention')
    return dict(threshold=_summary([seed['threshold'] for seed in seeds]),
                metrics={name: _summary([seed['metrics'][name] for seed in seeds]) for name in names},
                worst_abs_R_minus_1=_summary([seed['worst_abs_R_minus_1'] for seed in seeds]),
                regions={name: {metric: _summary([seed['regions'][name][metric] for seed in seeds])
                                for metric in ('R', 'abs_R_minus_1')} for name in regions},
                ks={name: _summary([seed['ks'][name]['statistic'] for seed in seeds]) for name in protected})


def run_scan(config):
    """Train and compare lambda points using validation rows only."""
    if not isinstance(config, dict) or set(config) - {'training', 'lambdas', 'efficiency', 'regions', 'strata', 'bootstrap_reps', 'bootstrap_seed', 'run_dir'}:
        raise ValueError('invalid scan configuration')
    cfg = deepcopy(config['training'])
    if 'event_weights' in cfg:
        raise ValueError('DisCo scan metrics are unweighted; use supervised runs for event_weights')
    lambdas = config['lambdas']
    if not isinstance(lambdas, list) or not lambdas or any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in lambdas) or len(set(lambdas)) != len(lambdas) or 0 not in lambdas:
        raise ValueError('lambdas must be distinct, finite, nonnegative and include zero')
    efficiency = config['efficiency']
    if type(efficiency) not in (int, float) or not 0 < efficiency <= 1:
        raise ValueError('invalid efficiency')
    if cfg.get('data', {}).get('test') or 'files' in cfg.get('working_point', {}):
        raise ValueError('scan forbids test and independent working_point files')
    cfg.pop('threshold', None)
    cfg['working_point'] = {'efficiency': efficiency}
    cfg['run_dir'] = str(Path(config['run_dir']) / 'point_0')
    cfg = validate_config(cfg)
    regions = config.get('regions', {})
    if not isinstance(regions, dict) or any(not isinstance(k, str) or not k or k == '__all__' for k in regions):
        raise ValueError('invalid region names')
    regions = {name: _selection(rule) for name, rule in regions.items()}
    strata = config.get('strata', [])
    if not isinstance(strata, list) or any(not isinstance(k, str) or not k for k in strata) or len(set(strata)) != len(strata):
        raise ValueError('strata must be distinct column names')
    reps, bootstrap_seed = config.get('bootstrap_reps', 0), config.get('bootstrap_seed', 0)
    if type(reps) is not int or reps < 0 or type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError('invalid bootstrap settings')
    names = {cfg['target']} | set(cfg['disco']['protected']) | set(cfg['group_by']) | set(strata) | set(_raw_features(cfg))
    for rule in regions.values(): names.update(selection_variables(rule))
    input_files = cfg['data']['train'] + cfg['data']['validation']
    fingerprints = [_sha256(path) for path in input_files]
    columns = _columns(cfg, names)
    if fingerprints != [_sha256(path) for path in input_files]:
        raise ValueError('scan inputs changed while reading')
    out = Path(config['run_dir'])
    out.mkdir(parents=True, exist_ok=False)
    from main import train_supervised
    points, reference = [], None
    for index, strength in enumerate(sorted(lambdas)):
        point_cfg = deepcopy(cfg)
        point_cfg['disco']['lambda'] = strength
        point_cfg['run_dir'] = str(out / f'point_{index}')
        train_supervised(point_cfg)
        path = Path(point_cfg['run_dir'])
        manifest = verify_supervised_run(path)
        if fingerprints != [_sha256(path) for path in input_files]:
            raise ValueError('scan inputs changed')
        with np.load(path/'splits.npz') as data:
            split = {key: data[key].copy() for key in data.files}
        if reference is None:
            reference = split
        elif split.keys() != reference.keys() or any(not np.array_equal(split[k], reference[k]) for k in split):
            raise ValueError('scan split or input order changed')
        with np.load(path/'predictions.npz') as data:
            score = data['probabilities'][:, cfg['pos_class']].copy()
            selected = data['selected'].copy()
        mask = split['role'] == 'validation'
        y, score, selected = split['target'][mask], score[mask], selected[mask]
        aligned = _aligned_columns(columns, split, mask)
        masks = {'__all__': np.ones(len(y), dtype=bool)}
        masks.update({name: evaluate_selection(rule, aligned) for name, rule in regions.items()})
        groups = list(zip(*(aligned[k].tolist() for k in cfg['group_by']))) if cfg['group_by'] else None
        periods = list(zip(*(aligned[k].tolist() for k in strata))) if strata else None
        if index == 0: baseline = selected.copy()
        comparison = compare_selections(y, baseline, selected, cfg['pos_class'], masks, strata=periods,
                                        groups=groups, bootstrap_reps=reps, seed=bootstrap_seed)
        group_metrics = []
        if periods is not None:
            for key in dict.fromkeys(periods):
                sub = np.array([value == key for value in periods])
                group_metrics.append(dict(value=list(key), **_metrics(y[sub], score[sub], selected[sub], cfg['pos_class'])))
        ks = _ks(cfg, y, selected, aligned)
        deviations = [comparison['overall'][name]['selected_abs_R_minus_1'] for name in regions]
        worst = max(deviations) if deviations and all(v is not None for v in deviations) else None
        from .supervised import predict_supervised_members
        members = predict_supervised_members(path, aligned)
        seeds = []
        for member, probabilities in zip(manifest['members'], members):
            member_score = probabilities[:, cfg['pos_class']]
            wp = lock_threshold(cfg, member_score, y, np.full(len(y), 'validation'))
            member_selected = member_score >= wp['threshold']
            member_comparison = compare_selections(y, member_selected, member_selected, cfg['pos_class'], masks)
            seed_regions = {name: {'R': member_comparison['overall'][name]['selected_R'],
                                   'abs_R_minus_1': member_comparison['overall'][name]['selected_abs_R_minus_1']}
                            for name in regions}
            seeds.append(dict(seed=member['seed'], threshold=wp['threshold'],
                              metrics=_metrics(y, member_score, member_selected, cfg['pos_class']),
                              regions=seed_regions, ks=_ks(cfg, y, member_selected, aligned),
                              worst_abs_R_minus_1=member_comparison['worst']['selected']))
        points.append(dict(lambda_value=strength, run_dir=str(path), threshold=manifest['working_point']['threshold'],
                           metrics=_metrics(y, score, selected, cfg['pos_class']), strata=group_metrics, ks=ks,
                           comparison=comparison, worst_abs_R_minus_1=worst, seeds=seeds,
                           seed_summary=_seed_summary(seeds, regions, cfg['disco']['protected'])))
    _pareto(points)
    report = dict(config=config, input_sha256=fingerprints, uncertainty='Paired group bootstrap on frozen scores and frozen thresholds; no retraining or threshold refit.', points=points)
    (out/'scan.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out/'scan.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['lambda', 'auc', 'signal_retention', 'background_retention', 'worst_abs_R_minus_1', 'pareto', 'threshold', 'run_dir'])
        writer.writeheader()
        for point in points:
            writer.writerow({'lambda': point['lambda_value'], **point['metrics'], **{k: point[k] for k in ('worst_abs_R_minus_1', 'pareto', 'threshold', 'run_dir')}})
    with (out/'scan_seeds.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['lambda', 'seed', 'threshold', 'auc', 'signal_retention', 'background_retention', 'worst_abs_R_minus_1'])
        writer.writeheader()
        for point in points:
            for seed in point['seeds']:
                writer.writerow({'lambda': point['lambda_value'], 'seed': seed['seed'], 'threshold': seed['threshold'],
                                 **seed['metrics'], 'worst_abs_R_minus_1': seed['worst_abs_R_minus_1']})
    from .scan_plots import plot_scan
    plot_scan(report, out)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    run_scan(json.loads(Path(args.config).read_text()))
