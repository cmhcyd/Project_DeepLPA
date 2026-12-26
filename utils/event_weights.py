"""Role-local weights for supervised ROOT samples."""
import json

import numpy as np

from .expressions import evaluate_expression, extract_expression_variables
from .weighted import evaluate_weights


def validate_weights(cfg):
    spec = cfg['event_weights']
    allowed = {'train', 'validation', 'calibration', 'evaluation', 'evaluation_role',
               'evaluation_unit', 'weight_distribution', 'bootstrap_reps', 'seed', 'expected_yields'}
    if not isinstance(spec, dict) or spec.keys() - allowed:
        raise ValueError('invalid event_weights configuration')
    if 'calibration' in spec and 'working_point' not in cfg:
        raise ValueError('calibration weights require a working_point')
    for role in ('train', 'validation', 'calibration'):
        if role == 'calibration' and 'working_point' not in cfg:
            continue
        entry = spec.setdefault(role, {'expression': '1'})
        if not isinstance(entry, dict) or entry.keys() - {'expression', 'normalization'}:
            raise ValueError(f'invalid {role} weights')
        extract_expression_variables(entry.get('expression'))
        if entry.setdefault('normalization', 'mean_one' if role == 'train' else 'none') not in ('mean_one', 'none'):
            raise ValueError(f'invalid {role} weight normalization')
    evaluation = spec.setdefault('evaluation', {'nominal': '1'})
    if not isinstance(evaluation, dict) or not evaluation:
        raise ValueError('expected named evaluation weights')
    for name, expr in evaluation.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('invalid weight name')
        extract_expression_variables(expr)
    if spec.setdefault('evaluation_role', 'test' if cfg['data']['test'] else 'validation') not in ('validation', 'test', 'eval_only'):
        raise ValueError('invalid evaluation_role')
    if spec.setdefault('evaluation_unit', 'candidate') not in ('candidate', 'event'):
        raise ValueError('invalid evaluation_unit')
    if spec.setdefault('weight_distribution', 'per_candidate') not in ('per_candidate', 'divide_by_candidate_count'):
        raise ValueError('invalid weight_distribution')
    if (spec['evaluation_unit'] == 'event' or spec['weight_distribution'] != 'per_candidate') and not cfg['group_by']:
        raise ValueError('event aggregation requires group_by')
    for key in ('bootstrap_reps', 'seed'):
        if type(spec.setdefault(key, 0)) is not int or spec[key] < 0:
            raise ValueError(f'invalid event_weights.{key}')
    if 'expected_yields' in spec:
        yields = spec['expected_yields']
        if (not isinstance(yields, dict) or set(yields) != {'signal', 'background'} or
                any(type(v) not in (float, int) or v < 0 for v in yields.values())):
            raise ValueError('expected_yields requires nonnegative signal and background')


def input_columns(cfg):
    """Read a weight branch only from files that supply its role."""
    spec = cfg['event_weights']
    fields = {role: set() for role in ('train', 'validation', 'calibrate', 'test')}
    source = {'validation': 'validation' if cfg['data']['validation'] else 'train',
              'calibrate': 'calibrate', 'eval_only': 'train', 'train': 'train',
              'test': 'test' if cfg['data']['test'] else 'train'}
    for role in ('train', 'validation', 'calibration'):
        if role not in spec:
            continue
        target = ('calibrate' if 'files' in cfg['working_point'] else 'validation') if role == 'calibration' else role
        fields[source[target]].update(extract_expression_variables(spec[role]['expression']))
    for expr in spec['evaluation'].values():
        fields[source[spec['evaluation_role']]].update(extract_expression_variables(expr))
    return fields


def group_ids(cfg, cols, mask):
    if not cfg['group_by']:
        return np.arange(mask.sum())
    # Keep each key's integer dtype, including mixed int64/uint64 identifiers.
    keys = np.rec.fromarrays([cols[k][mask] for k in cfg['group_by']])
    return np.unique(keys, return_inverse=True)[1].reshape(-1)


def _vector(expr, cols, mask):
    data = {k: cols[k][mask] for k in extract_expression_variables(expr)}
    if any(np.ma.is_masked(values) for values in data.values()):
        raise ValueError(f'missing weight inputs for selected role: {expr}')
    w = np.broadcast_to(evaluate_expression(expr, data, float_arithmetic=True), (mask.sum(),)).astype(float)
    if not len(w) or not np.isfinite(w).all():
        raise ValueError(f'empty sample or nonfinite event weight: {expr}')
    return w


def constant_per_event(values, ids):
    first = np.empty(ids.max()+1, dtype=values.dtype)
    first[ids] = values
    if not np.array_equal(first[ids], values):
        raise ValueError('inconsistent labels or weights within an event')
    return first


def _distribute(w, ids):
    constant_per_event(w, ids)
    return w / np.bincount(ids)[ids]


def _normalize(w, spec):
    if spec['normalization'] == 'none':
        return w
    scaled = w / w.max()
    return scaled / scaled.mean()


def fit_weights(cfg, cols, roles):
    spec = cfg['event_weights']
    result = {}
    for role in ('train', 'validation', 'calibration'):
        if role not in spec:
            continue
        source = ('calibrate' if 'files' in cfg['working_point'] else 'validation') if role == 'calibration' else role
        mask = roles == source
        w = _vector(spec[role]['expression'], cols, mask)
        if (w < 0).any() or not (w > 0).any():
            raise ValueError(f'{role} weights must be nonnegative with positive sum')
        # Rank with the original scale: normalization can move a threshold
        # across an exact cumulative-weight boundary.
        original = w
        if spec['weight_distribution'] == 'divide_by_candidate_count' and not (role == 'calibration' and spec['evaluation_unit'] == 'event'):
            w = _distribute(w, group_ids(cfg, cols, mask))
        if role == 'validation' and 'model_selection' in cfg:
            result['selection'] = original if spec['evaluation_unit'] == 'event' else w
        result[role] = w if role == 'calibration' else _normalize(w, spec[role])
    return result


def classification_loss(criterion, logits, labels, weights):
    import torch
    losses = criterion(logits, labels)
    if losses.shape != labels.shape:
        raise ValueError('event weights require one unreduced loss per candidate')
    # Keep the original cross-entropy class-weight denominator, not the sum
    # of event weights in this minibatch (which would hide the yield scale).
    denominator = len(labels)
    if isinstance(criterion, torch.nn.CrossEntropyLoss) and criterion.weight is not None:
        denominator = criterion.weight[labels].sum()
    return (losses * weights).sum() / denominator


def max_per_event(ids, scores):
    maximum = np.full(ids.max()+1, -np.inf, dtype=scores.dtype)
    np.maximum.at(maximum, ids, scores)
    return maximum


def event_view(ids, labels, scores, weights):
    return (constant_per_event(labels, ids), max_per_event(ids, scores),
            {k: constant_per_event(w, ids) for k,w in weights.items()})


def evaluation(cfg, cols, mask, scores, selected):
    spec = cfg['event_weights']
    if not mask.any():
        raise ValueError('empty event_weights evaluation role')
    ids = group_ids(cfg, cols, mask)
    labels = cols[cfg['target']][mask]
    if not np.isin(labels, np.arange(cfg['num_classes'])).all():
        raise ValueError('evaluation requires class labels')
    weights = {k: _vector(expr, cols, mask) for k,expr in spec['evaluation'].items()}
    if spec['evaluation_unit'] == 'event':
        labels, scores, weights = event_view(ids, labels, scores, weights)
        selected = np.bincount(ids, weights=selected) > 0
        ids = np.arange(len(labels))
    elif spec['weight_distribution'] == 'divide_by_candidate_count':
        weights = {k: _distribute(w, ids) for k,w in weights.items()}
    report = evaluate_weights(labels == cfg['pos_class'], scores, selected, weights, ids,
                              bootstrap_reps=spec['bootstrap_reps'], seed=spec['seed'],
                              expected_yields=spec.get('expected_yields'))
    return report, weights


def save_report(cfg, cols, roles, score, selected, weights, run):
    import matplotlib.pyplot as plt
    spec = cfg['event_weights']
    mask = roles == spec['evaluation_role']
    report, variants = evaluation(cfg, cols, mask, score[mask], selected[mask])
    series = {k: w for k, w in weights.items() if k != 'selection'}
    series.update({f'evaluation/{name}': w for name,w in variants.items()})
    if 'calibration' in weights and spec['evaluation_unit'] == 'event':
        role = 'calibrate' if 'files' in cfg['working_point'] else 'validation'
        ids = group_ids(cfg, cols, roles == role)
        series['calibration'] = constant_per_event(weights['calibration'], ids)
    if 'calibration' in series:
        series['calibration'] = _normalize(series['calibration'], spec['calibration'])
    summary = {}
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    limits = min(w.min() for w in series.values()), max(w.max() for w in series.values())
    for name,w in series.items():
        summary[name] = dict(entries=len(w), minimum=float(w.min()), maximum=float(w.max()),
                             negative=int((w<0).sum()), zero=int((w==0).sum()), sumw=float(w.sum()))
        ax.hist(w, bins=40, range=limits, histtype='step', label=name)
    ax.set(xlabel='Weight', ylabel='Entries', yscale='log')
    ax.legend()
    fig.savefig(run/'weights.png')
    plt.close(fig)
    output = dict(config=spec, distributions=summary, evaluation=report)
    (run/'weights.json').write_text(json.dumps(output, indent=2, allow_nan=False))
