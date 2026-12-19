"""Replay saved classifiers on their original, ordered event records."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from utils import physics_diagnostics as metrics
from utils.expressions import evaluate_selection
from utils.decorrelation import ConditionalQuantileCalibrator, compare_decorrelation_runs
from .runner import _protected
from .config import validate_cwola_config
from .runner import _model, _normalize, _score, _logits, _ensemble, train_cwola, _training_data, _array_digest


def diagnose(run_dir, *, plots=True):
    run = Path(run_dir)
    manifest = json.loads((run/'manifest.json').read_text())
    cfg = validate_cwola_config(manifest['config'])
    diag = cfg['diagnostics']
    note = manifest['score_disclaimer']
    expected = manifest.get('input_fingerprint')
    if not isinstance(expected, dict):
        raise ValueError('missing training input fingerprint; cannot verify OOF replay')
    x, mask, mixture, counts, names, observed, _ = _training_data(cfg, expected)
    with np.load(run/'splits.npz') as saved:
        if (not np.array_equal(counts, saved['file_event_counts']) or names != manifest['feature_names']
                or not np.array_equal(mixture, saved['mixture_id'])):
            raise ValueError('training inputs no longer match the manifest and splits')
        folds = saved['cwola_fold']
        if _array_digest(folds) != manifest.get('fold_sha256'):
            raise ValueError('saved fold fingerprint mismatch')
    directory = run/'diagnostics'
    directory.mkdir(exist_ok=True)
    predictions, histories, inactive = [], [], []
    score = np.empty(len(x), dtype='f4')
    active = folds >= 0
    if cfg['calibration']['enabled']:
        cal_x = _protected(observed, cfg['calibration'], cfg)
        ranks = np.empty_like(score)
        inactive_ranks = []
    for k in range(cfg['split']['n_folds']):
        folder = run/f'fold_{k}'
        with np.load(folder/'scaler.npz') as scaler:
            inputs = _normalize(x, mask, scaler)
        model = _model(cfg, inputs.shape[1])
        model.load_state_dict(torch.load(folder/'model.pt', map_location='cpu', weights_only=True))
        logits = _logits(model, inputs, 'cpu', cfg['training']['batch_size'])
        predictions.append(_score(logits))
        score[folds == k] = predictions[-1][folds == k]
        inactive.append(logits[~active])
        if cfg['calibration']['enabled']:
            mapper = ConditionalQuantileCalibrator.load(folder/'calibrator.npz')
            ranks[folds == k] = mapper.transform(score[folds == k], cal_x[folds == k])
            inactive_ranks.append(mapper.transform(predictions[-1][~active], cal_x[~active]))
        histories.append(json.loads((folder/'history.json').read_text()))
    if (~active).any():
        score[~active] = _ensemble(inactive, cfg['training']['ensemble_mode'])
    protected = {k: np.asarray(observed[k], dtype=float) for k in cfg['variables']['protected_branches']}
    regions = {k: evaluate_selection(spec, observed) for k, spec in diag['regions'].items()}
    reference = regions[diag['reference_region']] if 'reference_region' in diag else active
    if diag['retention_quantiles'] and not reference.any():
        raise ValueError('empty threshold reference region')
    def describe(values):
        cuts = list(diag['thresholds']) + [float(np.quantile(values[reference], 1-q)) for q in diag['retention_quantiles']]
        auc = float(roc_auc_score(mixture[active], values[active]))
        return {'thresholds': cuts, 'oof_auc': auc,
                'sculpting': {k: metrics.sculpting(v, values, cuts, diag['bins']) for k, v in protected.items()},
                'oof': {'oof_auc': auc, 'sculpting': {k: metrics.sculpting(v[active], values[active], cuts, diag['bins']) for k, v in protected.items()}}}

    summary = describe(score)
    thresholds, shapes = summary['thresholds'], summary['sculpting']
    summary.update(score_disclaimer=note, score_branch='cwola_score', shuffle_mixture_labels=cfg['controls']['shuffle_mixture_labels'])
    if cfg['calibration']['enabled']:
        if (~active).any(): ranks[~active] = np.mean(inactive_ranks, axis=0)
        summary['calibrated'] = describe(ranks)
        summary['calibrated'].update(score_branch='cwola_score_cal', score_disclaimer=manifest['calibration_disclaimer'])
    if plots:
        summary['roc'] = metrics.roc_diagnostics(directory, mixture, folds, predictions, histories, note)
        summary.update(metrics.compare_regions(regions, score, protected, thresholds, diag['bins']))
        for i, (name, shape) in enumerate(shapes.items()):
            metrics.plot_sculpting(shape, name, directory/f'sculpting_{i}', note)
        rows = metrics.correlations(x, mask & active[:, None], names, protected,
                                    diag['corr_warn_threshold'], diag['dcor_warn_threshold'])
        summary['warnings'] = [row for row in rows if row['warning']]
        if rows:
            metrics.plot_correlations(rows, directory, note)
    metrics.save_json(directory/'diagnostics_summary.json', summary)
    return summary


diagnose_cwola = diagnose


def compare_cwola_runs(run_specs, output_dir):
    reports = {}
    for name, path in dict(run_specs).items():
        report = Path(path)/'diagnostics/diagnostics_summary.json'
        reports[name] = json.loads(report.read_text()) if report.exists() else diagnose(path, plots=False)
    return compare_decorrelation_runs(reports, output_dir)


def ablate(config):
    cfg = validate_cwola_config(config)
    features = cfg['variables']['features']
    names = features['scalar_branches'] + [k for k, _ in features['array_spec']] + [d['name'] for d in features.get('derived', [])]
    groups = cfg['controls'].get('ablation_groups') or {k: [k] for k in names}
    root = Path(cfg['output']['run_dir'])/'ablation'
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (name, drop) in enumerate([('baseline', [])] + list(groups.items())):
        current = deepcopy(cfg)
        current['variables']['features']['drop_features'] = drop
        current['data'].update(eval_sets={}, per_file=False)
        current['diagnostics']['enabled'] = False
        run = root/f'run_{i}'
        current['output'] = {'run_dir': str(run), 'output_root': str(run/'scores.root')}
        train_cwola(current)
        with np.load(run/'splits.npz') as split:
            if not i:
                baseline = split['cwola_fold']
            elif not np.array_equal(baseline, split['cwola_fold']):
                raise ValueError('ablation split changed')
        result = diagnose(run, plots=False)
        jsd = {key: [cut['jsd'] for cut in shape['cuts']] for key, shape in result['sculpting'].items()}
        if not i:
            base_auc, base_jsd = result['oof_auc'], jsd
        delta = {key: [v-b if v is not None and b is not None else None for v, b in zip(vals, base_jsd[key])]
                 for key, vals in jsd.items()}
        rows.append(dict(group=name, drop_features=drop, oof_auc=result['oof_auc'], delta_auc=result['oof_auc']-base_auc,
                         thresholds=result['thresholds'], jsd=jsd, delta_jsd=delta))
    summary = {'score_disclaimer': result['score_disclaimer'], 'rows': rows}
    metrics.save_json(root/'ablation_summary.json', summary)
    metrics.save_table(root/'ablation_summary.csv', [{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows])
    return summary
