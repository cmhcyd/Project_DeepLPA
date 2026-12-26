"""Train-only numerical encodings for masked feature matrices."""
import numpy as np


def validate_encoding(spec):
    modes = ('standard', 'robust', 'quantile', 'ple', 'tree_ple',
             'standard_ple', 'standard_tree_ple')
    if not isinstance(spec, dict) or set(spec) - {'mode', 'bins', 'min_samples_leaf', 'append_valid_mask'}:
        raise ValueError('invalid numeric encoding specification')
    result = {'mode': spec.get('mode'), 'bins': spec.get('bins', 16),
              'min_samples_leaf': spec.get('min_samples_leaf', 20),
              'append_valid_mask': spec.get('append_valid_mask', False)}
    if result['mode'] not in modes:
        raise ValueError('invalid numeric encoding mode')
    for name, minimum in (('bins', 2), ('min_samples_leaf', 1)):
        if type(result[name]) is not int or result[name] < minimum:
            raise ValueError('invalid ' + name)
    if type(result['append_valid_mask']) is not bool:
        raise ValueError('invalid append_valid_mask')
    return result


def _input(x, mask):
    x, mask = np.asarray(x), np.asarray(mask)
    if x.ndim != 2 or mask.shape != x.shape or mask.dtype != bool:
        raise ValueError('expected a matrix and matching boolean mask')
    return x, mask & np.isfinite(x)


def fit_encoding(x, mask, y, spec, impute='median'):
    from .preprocessing import fit_masked_scaler
    spec = validate_encoding(spec)
    x, valid = _input(x, mask)
    if impute not in ('median', 'mean'):
        raise ValueError('invalid imputation method')
    mode = spec['mode']
    if 'tree_ple' in mode:
        from sklearn.tree import DecisionTreeClassifier
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(x):
            raise ValueError('labels must match training rows')
    state = fit_masked_scaler(x, valid, impute, spec['append_valid_mask'])
    state.update(mode=mode, bins=spec['bins'], min_samples_leaf=spec['min_samples_leaf'])
    if mode == 'robust':
        centers, scales = [], []
        for col, good in zip(x.T, valid.T):
            sample = col[good]
            q = np.quantile(sample, [0.25, 0.5, 0.75]) if len(sample) else [0., 0., 0.]
            centers.append(q[1])
            scales.append(q[2] - q[0] or 1.)
        state.update(center=np.array(centers)[None], scale=np.array(scales)[None])
    if mode in ('quantile', 'ple', 'tree_ple', 'standard_ple', 'standard_tree_ple'):
        nodes, ranks, offsets = [], [], [0]
        for col, good in zip(x.T, valid.T):
            sample = col[good].astype(float)
            if not len(sample):
                knots, positions = np.array([0.]), np.array([0.])
            elif 'tree_ple' in mode:
                tree = DecisionTreeClassifier(max_leaf_nodes=spec['bins'],
                                              min_samples_leaf=spec['min_samples_leaf'], random_state=0)
                tree.fit(sample.reshape(-1, 1), y[good])
                splits = tree.tree_.threshold[tree.tree_.feature >= 0]
                knots = np.unique(np.concatenate(([sample.min()], splits, [sample.max()])))
                positions = np.zeros(len(knots))
            else:
                quantiles = np.linspace(0., 1., spec['bins'] + 1)
                raw = np.quantile(sample, quantiles)
                knots, first, counts = np.unique(raw, return_index=True, return_counts=True)
                positions = np.add.reduceat(quantiles, first) / counts
            nodes.extend(knots)
            ranks.extend(positions)
            offsets.append(len(nodes))
        state.update(nodes=np.asarray(nodes), ranks=np.asarray(ranks), offsets=np.asarray(offsets))
    return {key: np.asarray(value) for key, value in state.items()}


def apply_encoding(x, mask, state):
    from .preprocessing import apply_masked_scaler
    x, valid = _input(x, mask)
    if 'mode' not in state:
        return apply_masked_scaler(x, valid, state)
    mode = str(state['mode'])
    if x.shape[1] != np.asarray(state['counts']).size:
        raise ValueError('numeric encoding feature count mismatch')
    valid &= state['counts'] > 0
    values = np.where(valid, x, state['fill_values'])
    n_features = x.shape[1]
    continuous = mode in ('standard', 'robust', 'standard_ple', 'standard_tree_ple')
    encoded = mode in ('quantile', 'ple', 'tree_ple', 'standard_ple', 'standard_tree_ple')
    if not continuous and not encoded:
        raise ValueError('invalid saved numeric encoding mode')
    widths = (np.maximum(np.diff(state['offsets']) - 1, 1) if encoded and mode != 'quantile'
              else np.ones(n_features, dtype=int) if encoded else np.zeros(n_features, dtype=int))
    append = bool(state['append_valid_mask'])
    result = np.empty((len(x), int(widths.sum()) + n_features * (continuous + append)), dtype='f4')
    position = 0
    if continuous:
        center, scale = (state['center'], state['scale']) if mode == 'robust' else (state['mean'], state['std'])
        result[:, :n_features] = (values - center) / scale
        position = n_features
    if encoded:
        for i, width in enumerate(widths):
            start, end = state['offsets'][i:i + 2]
            knots = state['nodes'][start:end]
            if mode == 'quantile':
                result[:, position] = np.interp(values[:, i], knots, state['ranks'][start:end])
            elif len(knots) == 1:
                result[:, position] = 0.
            else:
                result[:, position:position + width] = np.clip(
                    (values[:, i, None] - knots[:-1]) / np.diff(knots), 0., 1.)
            position += width
    if append:
        result[:, position:] = valid
    if not np.isfinite(result).all():
        raise ValueError('nonfinite encoded features')
    return result
