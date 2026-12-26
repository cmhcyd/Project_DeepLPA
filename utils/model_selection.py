import math
from decimal import Decimal, ROUND_CEILING

import numpy as np


def validate_model_selection(spec):
    if not isinstance(spec, dict) or set(spec) - {"metric", "efficiencies", "region"}:
        raise ValueError("Model selection must contain only metric, efficiencies, and optional region")
    if spec.get("metric") != "background_efficiency":
        raise ValueError("Unsupported model-selection metric")
    efficiencies = spec.get("efficiencies")
    if not isinstance(efficiencies, list) or not efficiencies:
        raise ValueError("efficiencies must be a non-empty list")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0 < value <= 1 for value in efficiencies):
        raise ValueError("efficiencies must be finite numbers in (0, 1]")

    validated = {"metric": "background_efficiency", "efficiencies": list(efficiencies)}
    if "region" in spec:
        region = spec["region"]
        if (not isinstance(region, dict) or set(region) != {"column", "low", "high"}
                or not isinstance(region["column"], str) or not region["column"]
                or any(isinstance(region[key], bool) or not isinstance(region[key], (int, float))
                       or not math.isfinite(region[key]) for key in ("low", "high"))
                or region["low"] >= region["high"]):
            raise ValueError("region must contain a column and finite low < high bounds")
        validated["region"] = dict(region)
    return validated


def _validate_weights(weights, length):
    weights = np.asarray(weights)
    if (weights.ndim != 1 or len(weights) != length or weights.dtype.kind not in 'iuf'
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.any(weights > 0)):
        raise ValueError("weights must be finite, nonnegative, equal-length 1D values with positive sum")
    return weights


def _thresholds(scores, weights, efficiencies):
    order = np.argsort(scores)[::-1]
    order = order[weights[order] > 0]
    ordered = weights[order]
    cumulative = np.cumsum(ordered, dtype=np.longdouble)
    uniform = np.all(ordered == ordered[0])
    for efficiency in efficiencies:
        numerator, denominator = Decimal(str(efficiency)).as_integer_ratio()
        if efficiency == 1:
            index = len(order) - 1
        elif uniform:
            index = (numerator * len(order) - 1) // denominator
        else:
            target = cumulative[-1] * np.longdouble(str(efficiency))
            index = int(np.searchsorted(cumulative, target))
            # Resolve ambiguous ranks exactly when tiny contributions are lost
            # to rounding at the requested efficiency boundary.
            near = cumulative[max(0, index-1):index+1]
            if np.any(abs(near-target) <= 4 * len(order) * np.finfo(np.longdouble).eps * target):
                ratios = [x.item().as_integer_ratio() for x in ordered]
                scale = max(d for _, d in ratios)
                units = [n * (scale // d) for n, d in ratios]
                remaining = numerator * sum(units)
                for index, weight in enumerate(units):
                    remaining -= weight * denominator
                    if remaining <= 0:
                        break
        yield scores[order[index]]


def weighted_threshold(scores, weights, efficiency):
    scores = np.asarray(scores)
    if (scores.ndim != 1 or not len(scores) or scores.dtype.kind not in 'iuf'
            or not np.isfinite(scores).all()):
        raise ValueError("scores must be non-empty, finite 1D values")
    weights = _validate_weights(weights, len(scores))
    if (isinstance(efficiency, bool) or not isinstance(efficiency, (int, float))
            or not math.isfinite(efficiency) or not 0 < efficiency <= 1):
        raise ValueError("efficiency must be a finite number in (0, 1]")

    return float(next(_thresholds(scores, weights, [efficiency])))


def selection_loss(scores, labels, pos_class, spec, weights=None):
    spec = validate_model_selection(spec)
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if scores.ndim != 1 or labels.ndim != 1 or len(scores) != len(labels) or not len(scores):
        raise ValueError("scores and labels must be non-empty, equal-length 1D arrays")
    if (scores.dtype.kind not in 'iuf' or not np.isfinite(scores).all()
            or labels.dtype.kind not in 'iub' or np.any(labels < 0)
            or isinstance(pos_class, bool) or not isinstance(pos_class, (int, np.integer))
            or pos_class < 0):
        raise ValueError("scores must be finite; labels and pos_class must be nonnegative integers")
    signal = scores[labels == pos_class]
    background = scores[labels != pos_class]
    if not len(signal) or not len(background):
        raise ValueError("both signal and background classes are required")

    if weights is not None:
        weights = _validate_weights(weights, len(scores))
        signal_weights = weights[labels == pos_class]
        background_weights = weights[labels != pos_class]
        if not np.any(signal_weights > 0) or not np.any(background_weights > 0):
            raise ValueError("both signal and background must have positive weight")
        total = background_weights.sum(dtype=np.longdouble)
        thresholds = _thresholds(signal, signal_weights, spec['efficiencies'])
        return float(np.mean([background_weights[background >= t].sum(dtype=np.longdouble) / total
                              for t in thresholds]))

    sorted_signal = np.sort(signal)[::-1]
    acceptances = []
    for efficiency in spec["efficiencies"]:
        rank = int((Decimal(str(efficiency)) * len(signal)).to_integral_value(rounding=ROUND_CEILING))
        threshold = sorted_signal[rank - 1]
        acceptances.append(np.count_nonzero(background >= threshold) / len(background))
    return float(np.mean(acceptances))
