"""Working points for development samples; never fit cuts on evaluation data."""

import math
import numbers

import numpy as np

from .model_selection import weighted_threshold


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value) or (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        raise ValueError(f"invalid {name}")
    return value


def _yields(expected_yields):
    if not isinstance(expected_yields, dict) or set(expected_yields) != {"signal", "background"}:
        raise ValueError("expected_yields must contain exactly signal and background")
    s = _number(expected_yields["signal"], "signal yield", 0)
    b = _number(expected_yields["background"], "background yield", 0)
    if s == 0:
        raise ValueError("expected signal yield must be positive")
    return s, b


def physics_metrics(signal_efficiency, background_efficiency, expected_yields, *, a=3.,
                    background_relative_uncertainty=None):
    """Return expected counts and discovery metrics; undefined quantities are None."""
    se = _number(signal_efficiency, "signal efficiency", 0, 1)
    be = _number(background_efficiency, "background efficiency", 0, 1)
    a = _number(a, "a", 0)
    rel = None if background_relative_uncertainty is None else _number(
        background_relative_uncertainty, "background relative uncertainty", 0)
    s0, b0 = _yields(expected_yields)
    s, b = np.longdouble(se) * s0, np.longdouble(be) * b0

    result = dict(expected_signal=float(s), expected_background=float(b), asimov_sys=None)
    for key in ('s_over_sqrt_sb', 's_over_sqrt_b', 'punzi', 'asimov', 'asimov_sys'):
        if key == 'asimov_sys' and rel is None:
            continue
        value = float(_fom(key, se, s, b, a, rel))
        result[key] = value if math.isfinite(value) else None
    return result


def _fom(objective, se, s, b, a, rel):
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        if objective == 's_over_sqrt_sb':
            return s / np.sqrt(s + b)
        if objective == 's_over_sqrt_b':
            return s / np.sqrt(b)
        if objective == 'punzi':
            return se / (a / 2 + np.sqrt(b))
        r = s / b
        if objective == 'asimov' or rel == 0:
            z2 = np.where(r < 1e-5, s * r * (1 - r / 3 + r * r / 6),
                          2 * ((s + b) * np.log1p(r) - s))
        else:
            # Profile-likelihood counting experiment with t = sigma_b^2 / b.
            t = np.longdouble(rel) ** 2 * b
            term = (1 + r) * np.log1p(r / (1 + t + t * r)) - np.log1p(t * r / (1 + t)) / t
            z2 = np.where(r < 1e-5, s * r / (1 + t), 2 * b * term)
        return np.where(b > 0, np.sqrt(np.maximum(z2, 0)), np.nan)


def scan_working_points(signal, scores, weights, spec, *, expected_yields=None):
    """Scan tied scores together, using score >= threshold and development data only.

    Target objectives require a target in [0, 1]. Ties between optimal points
    select the highest threshold. An unrepresentable empty cut is rejected.
    """
    if not isinstance(spec, dict) or "objective" not in spec:
        raise ValueError("spec must be one working point dictionary")
    objective = spec["objective"]
    required = {
        "signal_efficiency": {"target"}, "background_rejection": {"target"},
        "s_over_sqrt_sb": set(), "s_over_sqrt_b": set(), "punzi": {"a"},
        "asimov": set(), "asimov_sys": {"background_relative_uncertainty"},
        "fixed": {"threshold"},
    }
    if not isinstance(objective, str) or objective not in required or set(spec) != {"objective"} | required[objective]:
        raise ValueError("invalid objective or spec fields")
    signal = np.asarray(signal)
    scores = np.asarray(scores)
    weights = np.asarray(weights)
    if signal.ndim != 1 or signal.dtype.kind != 'b' or scores.ndim != 1 or weights.ndim != 1 or not (len(signal) == len(scores) == len(weights)) or not len(signal):
        raise ValueError("inputs must be nonempty, equal-length 1D arrays with boolean signal")
    if scores.dtype.kind not in 'iuf' or weights.dtype.kind not in 'iuf':
        raise ValueError("scores and weights must be real")
    scores = scores.astype(float)
    weights = weights.astype(np.longdouble)
    if not np.isfinite(scores).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("scores and weights must be finite, weights nonnegative")
    sw, bw = weights[signal].sum(), weights[~signal].sum()
    if not np.isfinite(sw) or not np.isfinite(bw) or sw <= 0 or bw <= 0:
        raise ValueError("both classes must have positive finite weight")
    if expected_yields is not None:
        _yields(expected_yields)
    foms = {"s_over_sqrt_sb", "s_over_sqrt_b", "punzi", "asimov", "asimov_sys"}
    if objective in foms and expected_yields is None:
        raise ValueError("expected_yields is required for FOM objectives")
    a = _number(spec["a"], "a", 0) if objective == "punzi" else 3.
    rel = _number(spec["background_relative_uncertainty"], "background relative uncertainty", 0) if objective == "asimov_sys" else None
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sig, w = scores[order], signal[order], weights[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    empty = np.nextafter(sorted_scores[0], np.inf)
    if not np.isfinite(empty):
        raise ValueError("cannot represent an empty cut above maximum score")
    thresholds = np.r_[empty, sorted_scores[ends]]
    se = np.r_[0., np.cumsum(np.where(sig, w, 0))[ends] / sw]
    be = np.r_[0., np.cumsum(np.where(~sig, w, 0))[ends] / bw]
    se = np.minimum(se, 1.)
    be = np.minimum(be, 1.)
    if objective in foms:
        s0, b0 = _yields(expected_yields)
        result = _fom(objective, se, se*s0, be*b0, a, rel).astype(float)
        result[~np.isfinite(result)] = np.nan
        if np.isnan(result).all():
            raise ValueError("objective is undefined at every working point")
        index = int(np.nanargmax(result))
        values = [None if math.isnan(x) else x for x in result.tolist()]
    elif objective == "fixed":
        threshold = _number(spec["threshold"], "threshold")
        index = int(np.searchsorted(-thresholds, -threshold, side="right") - 1)
        index = max(index, 0)
        values = [None] * len(thresholds)
    else:
        target = _number(spec["target"], "target", 0, 1)
        values = [float(x) for x in (se if objective == "signal_efficiency" else 1 - be)]
        if objective == "signal_efficiency":
            cut = weighted_threshold(scores[signal], weights[signal], target) if target else empty
        else:
            # A rejected background must be strictly below the inclusive cut.
            boundary = -weighted_threshold(-scores[~signal], weights[~signal], target) if target else -np.inf
            cut = scores[signal & (weights > 0) & (scores > boundary)].min(initial=empty)
        index = int(np.searchsorted(-thresholds, -cut))
    return {"threshold": threshold if objective == "fixed" else float(thresholds[index]),
            "objective": objective, "signal_efficiency": float(se[index]),
            "background_efficiency": float(be[index]),
            "value": values[index],
            "scan": {"threshold": thresholds.tolist(), "signal_efficiency": [float(x) for x in se],
                     "background_efficiency": [float(x) for x in be], "value": values}}
