"""Dependency-aware scalar transforms and masked, train-only scaling."""
import numpy as np
from .expressions import extract_expression_variables, evaluate_expression
from .numeric import validate_encoding, fit_encoding, apply_encoding


def derived_dependencies(specs):
    if not isinstance(specs, list):
        raise ValueError('derived must be a list')
    expressions = {}
    for item in specs:
        if not isinstance(item, dict) or set(item) != {'name', 'expr'}:
            raise ValueError('derived requires name and expr')
        name = item['name']
        if not isinstance(name, str) or not name.isidentifier() or name in expressions:
            raise ValueError('invalid or duplicate derived name')
        expressions[name] = extract_expression_variables(item['expr'])
    resolved = {}

    def visit(name, ancestors):
        if name in ancestors:
            raise ValueError('cyclic derived expression')
        if name not in expressions:
            return {name}
        if name not in resolved:
            deps = set()
            for source in expressions[name]:
                deps.update(visit(source, ancestors | {name}))
            resolved[name] = deps
        return resolved[name]

    for name in expressions:
        visit(name, set())
    return resolved


def valid_values(values, sentinels):
    return np.isfinite(values) & ~np.isin(values, sentinels)


def derive_features(specs, columns, sentinels, n):
    expressions = {item['name']: item['expr'] for item in specs}
    values = dict(columns)
    masks = {key: valid_values(v, sentinels) for key, v in values.items()}
    for name in derived_dependencies(specs):
        expr = expressions[name]
        result = np.broadcast_to(evaluate_expression(expr, values), (n,))
        valid = valid_values(result, sentinels)
        for key in extract_expression_variables(expr):
            valid &= masks[key]
        values[name], masks[name] = result, valid
    return [(values[name], masks[name]) for name in expressions]


def fit_masked_scaler(x, valid_mask, impute='median', append_valid_mask=False):
    if impute not in ('median', 'mean') or valid_mask.shape != x.shape or valid_mask.dtype != bool:
        raise ValueError('invalid imputation method or mask')
    means, scales, fills, counts = [], [], [], []
    for col, mask in zip(x.T, valid_mask.T):
        sample = col[mask & np.isfinite(col)].astype(float)
        counts.append(len(sample))
        means.append(sample.mean() if len(sample) else 0.)
        scales.append((sample.std() or 1.) if len(sample) else 1.)
        fills.append(np.median(sample) if impute == 'median' and len(sample) else means[-1])
    fill = np.array(fills)[None]
    return dict(mean=np.array(means)[None], std=np.array(scales)[None], fill=fill, fill_values=fill,
                counts=np.array(counts), impute=impute, append_valid_mask=append_valid_mask)


def apply_masked_scaler(x, valid_mask, scaler):
    valid = valid_mask & np.isfinite(x) & (scaler['counts'] > 0)
    values = np.where(valid, x, scaler.get('fill_values', scaler['mean']))
    result = ((values - scaler['mean']) / scaler['std']).astype('f4')
    if not np.isfinite(result).all():
        raise ValueError('nonfinite scaled features')
    return np.column_stack((result, valid)) if scaler['append_valid_mask'] else result
