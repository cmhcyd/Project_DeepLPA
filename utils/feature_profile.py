"""Train-only descriptive profiles for numeric feature columns."""
import numpy as np


def profile_features(x, mask, names):
    """Return JSON-serializable diagnostics for each masked numeric column."""
    x, mask = np.asarray(x), np.asarray(mask)
    if x.ndim != 2 or not np.issubdtype(x.dtype, np.number):
        raise ValueError('x must be a numeric matrix')
    if mask.shape != x.shape or mask.dtype != bool:
        raise ValueError('mask must be a matching boolean matrix')
    if len(names) != x.shape[1] or any(not isinstance(name, str) for name in names):
        raise ValueError('names must match the feature columns')

    profiles = []
    for name, column, present in zip(names, x.T, mask.T):
        values = column[present & np.isfinite(column)].astype(float)
        valid, distinct = len(values), np.unique(values).size
        if not valid:
            kind, quantiles, outlier_fraction = 'empty', None, None
        else:
            q01, q25, q50, q75, q99 = np.quantile(values, [0.01, 0.25, 0.5, 0.75, 0.99])
            if distinct == 1:
                kind = 'constant'
            elif distinct == 2:
                kind = 'binary'
            elif distinct <= 10 and np.equal(values, np.floor(values)).all():
                kind = 'low-cardinality integer'
            else:
                kind = 'continuous'
            iqr = q75 - q25
            outlier_fraction = float(np.mean((values < q25 - 3 * iqr) | (values > q75 + 3 * iqr)))
            quantiles = dict(zip(('q01', 'q25', 'q50', 'q75', 'q99'),
                                 map(float, (q01, q25, q50, q75, q99))))
        profiles.append(dict(name=name, valid=int(valid), missing=int(len(column) - valid),
                             distinct=int(distinct), kind=kind, quantiles=quantiles,
                             outlier_fraction=outlier_fraction))
    return profiles
