"""Leakage-safe grouped out-of-fold evaluation of a fixed supervised configuration."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .supervised import _partition, _read, _train_partition, validate_config


def _metrics(labels, scores, selected, pos_class):
    signal = labels == pos_class
    s, b = int(signal.sum()), int((~signal).sum())
    passed_s, passed_b = int((selected & signal).sum()), int((selected & ~signal).sum())
    return dict(auc=float(roc_auc_score(signal, scores)), signal=s, background=b,
                selected_signal=passed_s, selected_background=passed_b,
                signal_efficiency=passed_s/s, background_efficiency=passed_b/b,
                background_rejection=1-passed_b/b)


def run_grouped_kfold(config, folds=5):
    """Train fold models and save replayable artifacts plus one OOF prediction per eligible row."""
    from main import import_class, train_one_epoch

    cfg = validate_config(config)
    if 'event_weights' in cfg:
        if config['event_weights'].get('evaluation_role', 'test') != 'test':
            raise ValueError('grouped K-fold evaluates weights on held-out test rows only')
        cfg['event_weights']['evaluation_role'] = 'test'
    if type(folds) is not int or folds < 2:
        raise ValueError('folds must be an integer of at least 2')
    if not cfg['group_by']:
        raise ValueError('grouped K-fold requires group_by')
    if cfg['data']['validation'] or cfg['data']['test'] or 'files' in cfg.get('working_point', {}):
        raise ValueError('grouped K-fold accepts training inputs only, without external calibration')
    cols, pool, initial, identity, fingerprints = _read(cfg)
    run = Path(cfg['run_dir'])
    run.mkdir(parents=True, exist_ok=False)
    base_roles = _partition(cfg, cols, pool, initial, run, fingerprints, split=False)
    eligible = np.flatnonzero(base_roles == 'train')
    labels = cols[cfg['target']]
    classes = set(range(cfg['num_classes']))
    if set(labels[eligible].tolist()) != classes:
        raise ValueError('eligible training pool must contain every class and no unknown labels')
    key_ids = {}
    groups = np.array([key_ids.setdefault(key, len(key_ids)) for key in
                       zip(*(cols[k][eligible].tolist() for k in cfg['group_by']))])
    if len(key_ids) < folds:
        raise ValueError('too few groups for outer folds')

    def split(y, g, count, seed):
        return StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)

    plans = []
    for index, (outer_train, held_out) in enumerate(split(labels[eligible], groups, folds, cfg['split_seed'])):
        y, g = labels[eligible[outer_train]], groups[outer_train]
        if set(labels[eligible[held_out]].tolist()) != classes:
            raise ValueError(f'outer fold {index} lacks a class; insufficient stratified groups')
        inner_count = max(2, round(1/cfg['val_ratio']))
        if len(np.unique(g)) < inner_count:
            raise ValueError(f'outer fold {index} has too few groups for inner validation')
        candidates = [(train, val) for train, val in split(y, g, inner_count, cfg['split_seed'] + index + 1)
                      if set(y[train].tolist()) == classes and set(y[val].tolist()) == classes and len(train) >= 2]
        if not candidates:
            raise ValueError(f'outer fold {index} cannot isolate stratified validation groups')
        train, val = min(candidates, key=lambda pair: abs(len(pair[1])/len(y) - cfg['val_ratio']))
        plans.append((eligible[outer_train[train]], eligible[outer_train[val]], eligible[held_out]))

    n = len(labels)
    oof = thresholds = None
    fold_id = np.full(n, -1, dtype=int)
    selected = np.full(n, -1, dtype=np.int8)
    configured_thresholds = np.full(n, np.nan)
    reports = []
    for index, (train, val, held_out) in enumerate(plans):
        folder = run/f'fold_{index}'
        folder.mkdir()
        roles = base_roles.copy()
        roles[eligible] = 'exclude'
        roles[train], roles[val], roles[held_out] = 'train', 'validation', 'test'
        audit = json.loads((run/'audit.json').read_text())
        fields = audit['fields']
        counts = Counter(zip(roles.tolist(), *(pool[key].tolist() for key in fields)))
        audit['final'] = [dict(role=key[0], values=list(key[1:]), count=count)
                          for key, count in sorted(counts.items())]
        audit['final_counts'] = dict(Counter(roles.tolist()))
        audit['scope_details'] = dict(before='full training source', after='full pre-split pool',
                                      forbid_counts='full pre-split training pool', final='this fold')
        (folder/'audit.json').write_text(json.dumps(audit, indent=2))
        _train_partition(cfg, cols, initial, identity, fingerprints, roles, folder, train_one_epoch, import_class)
        with np.load(folder/'predictions.npz') as data:
            if oof is None:
                oof = np.full((n, cfg['num_classes']), np.nan, dtype=data['probabilities'].dtype)
                thresholds = np.full(n, np.nan, dtype=oof.dtype)
            oof[held_out] = data['probabilities'][held_out]
            selected[held_out] = data['selected'][held_out]
        manifest = json.loads((folder/'manifest.json').read_text())
        threshold = manifest['working_point']['threshold']
        fold_id[held_out], thresholds[held_out] = index, threshold
        configured_thresholds[held_out] = threshold
        reports.append(dict(fold=index, train_rows=len(train), validation_rows=len(val), test_rows=len(held_out),
                            working_point=manifest['working_point'],
                            metrics=_metrics(labels[held_out], oof[held_out, cfg['pos_class']],
                                             selected[held_out].astype(bool), cfg['pos_class'])))
    if not np.all(fold_id[eligible] >= 0) or np.count_nonzero(fold_id >= 0) != len(eligible):
        raise RuntimeError('incomplete out-of-fold assignment')
    np.savez(run/'oof_predictions.npz', **identity, target=labels, source_role=base_roles,
             fold=fold_id, probabilities=oof, score=oof[:, cfg['pos_class']], threshold=thresholds,
             configured_threshold=configured_thresholds, selected=selected)
    report = dict(folds=reports, eligible_rows=len(eligible), excluded_rows=n-len(eligible),
                  threshold_semantics='threshold is cast to score dtype for selection; configured_threshold retains the original value',
                  metrics=_metrics(labels[eligible], oof[eligible, cfg['pos_class']],
                                   selected[eligible].astype(bool), cfg['pos_class']))
    if 'event_weights' in cfg:
        from .event_weights import evaluation
        report['weighted'], _ = evaluation(cfg, cols, fold_id >= 0, oof[eligible, cfg['pos_class']],
                                           selected[eligible].astype(bool))
    (run/'kfold_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='supervised JSON configuration')
    parser.add_argument('--folds', type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run_grouped_kfold(json.loads(Path(args.config).read_text()), args.folds), indent=2))


if __name__ == '__main__':
    main()
