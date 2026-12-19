"""Count-based comparison of paired selections with group bootstrap intervals."""

import math

import numpy as np


def _json_key(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, tuple):
        return [_json_key(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("strata values must be JSON scalars or tuples of them")


def _ratio(a, b):
    return float(a / b) if b else None


def _difference(a, b):
    return a - b if a is not None and b is not None else None


def _summarize(counts):
    # Axes: overall/local, signal/background, total/baseline/selected/gained/lost.
    scopes = {}
    for i, scope in enumerate(("global", "local")):
        scopes[scope] = {}
        for j, category in enumerate(("signal", "background")):
            total, baseline, selected, gained, lost = map(int, counts[i, j])
            base_rate = _ratio(baseline, total)
            selected_rate = _ratio(selected, total)
            scopes[scope][category] = {
                "denominator": total, "baseline_pass": baseline,
                "selected_pass": selected, "baseline_rate": base_rate,
                "selected_rate": selected_rate,
                "delta_rate": _difference(selected_rate, base_rate),
                "gained": gained, "lost": lost,
            }
    ratios = {}
    for model in ("baseline", "selected"):
        overall = scopes["global"]["signal"][model + "_rate"]
        local = scopes["local"]["signal"][model + "_rate"]
        r = _ratio(local, overall) if local is not None and overall is not None else None
        ratios[model + "_R"] = r
        ratios[model + "_abs_R_minus_1"] = abs(r - 1) if r is not None else None
    ratios["delta_R"] = _difference(ratios["selected_R"], ratios["baseline_R"])
    ratios["delta_abs_R_minus_1"] = _difference(
        ratios["selected_abs_R_minus_1"], ratios["baseline_abs_R_minus_1"])
    return {"counts": scopes, **ratios}


def _bootstrap_values(summary):
    values = {key: summary[key] for key in (
        "baseline_R", "selected_R", "delta_R", "baseline_abs_R_minus_1",
        "selected_abs_R_minus_1", "delta_abs_R_minus_1")}
    for scope in ("global", "local"):
        for category in ("signal", "background"):
            stats = summary["counts"][scope][category]
            for metric in ("baseline_rate", "selected_rate", "delta_rate"):
                values[f"{scope}_{category}_{metric}"] = stats[metric]
    return values


def _worst(report):
    regions = [value for name, value in report.items() if name != "__all__"]
    if not regions:
        return {"baseline": None, "selected": None, "delta": None}
    baseline = [value["baseline_abs_R_minus_1"] for value in regions]
    selected = [value["selected_abs_R_minus_1"] for value in regions]
    b = max(baseline) if all(value is not None for value in baseline) else None
    s = max(selected) if all(value is not None for value in selected) else None
    return {"baseline": b, "selected": s, "delta": _difference(s, b)}


def compare_selections(labels, baseline_selected, selected, pos_class, regions, *,
                       strata=None, groups=None, bootstrap_reps=0, seed=None):
    """Compare aligned selections. Delta always means selected minus baseline.

    Groups are resampled jointly across models, regions and strata. With no
    groups each row is an independent unit. Strata are reported as a list to
    preserve the type and precision of their keys in JSON.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    n = len(labels)

    def boolean_vector(values, name):
        array = np.asarray(values)
        if array.ndim != 1 or len(array) != n or array.dtype.kind != "b":
            raise ValueError(f"{name} must be a row-aligned boolean vector")
        return array

    baseline = boolean_vector(baseline_selected, "baseline_selected")
    chosen = boolean_vector(selected, "selected")
    if not isinstance(regions, dict) or not all(isinstance(k, str) for k in regions):
        raise ValueError("regions must map names to boolean vectors")
    region_masks = {k: boolean_vector(v, f"region {k}") for k, v in regions.items()}
    if not isinstance(bootstrap_reps, int) or isinstance(bootstrap_reps, bool) or bootstrap_reps < 0:
        raise ValueError("bootstrap_reps must be a nonnegative integer")

    def indices(keys, name):
        if len(keys) != n:
            raise ValueError(f"{name} must be row-aligned")
        lookup, unique, inverse = {}, [], []
        for key in keys:
            if isinstance(key, np.ndarray):
                key = tuple(key.tolist())
            try:
                if key not in lookup:
                    lookup[key] = len(unique)
                    unique.append(key)
                inverse.append(lookup[key])
            except TypeError as exc:
                raise ValueError(f"{name} keys must be hashable") from exc
        return unique, np.asarray(inverse, dtype=np.intp)

    group_keys, group_index = indices(range(n) if groups is None else groups, "groups")
    stratum_keys, stratum_index = indices(strata, "strata") if strata is not None else ([], None)
    strata_masks = [(None, np.ones(n, dtype=bool))]
    strata_masks += [(_json_key(key), stratum_index == i) for i, key in enumerate(stratum_keys)]
    signal = labels == pos_class
    category_masks = (signal, ~signal)
    selection_masks = (np.ones(n, dtype=bool), baseline, chosen,
                       ~baseline & chosen, baseline & ~chosen)
    group_count = len(group_keys)
    aggregated = []
    for _, stratum_mask in strata_masks:
        row = {}
        for name, region_mask in region_masks.items():
            tensor = np.zeros((group_count, 2, 2, 5), dtype=np.int64)
            for i, scope_mask in enumerate((stratum_mask, stratum_mask & region_mask)):
                for j, category_mask in enumerate(category_masks):
                    for k, selection_mask in enumerate(selection_masks):
                        mask = scope_mask & category_mask & selection_mask
                        tensor[:, i, j, k] = np.bincount(group_index[mask], minlength=group_count)
            row[name] = tensor
        aggregated.append(row)

    reports = []
    samples = []
    for row in aggregated:
        report, sample = {}, {}
        for name, tensor in row.items():
            summary = _summarize(tensor.sum(axis=0))
            report[name] = summary
            sample[name] = {key: [] for key in _bootstrap_values(summary)}
        reports.append(report)
        samples.append(sample)

    worst_samples = [{key: [] for key in ("baseline", "selected", "delta")} for _ in aggregated]
    rng = np.random.default_rng(seed)
    for _ in range(bootstrap_reps):
        if not group_count:
            break
        multiplicity = np.bincount(rng.integers(group_count, size=group_count), minlength=group_count)
        for row, sample, worst_sample in zip(aggregated, samples, worst_samples):
            summaries = {}
            for name, tensor in row.items():
                summaries[name] = _summarize(np.tensordot(multiplicity, tensor, axes=1))
                values = _bootstrap_values(summaries[name])
                for key, value in values.items():
                    if value is not None:
                        sample[name][key].append(value)
            worst = _worst(summaries)
            for key, value in worst.items():
                if value is not None:
                    worst_sample[key].append(value)
    for report, sample in zip(reports, samples):
        for name, metrics in sample.items():
            report[name]["bootstrap"] = {
                key: {"ci95": [float(x) for x in np.quantile(values, [0.025, 0.975])] if values else None,
                      "valid": len(values)}
                for key, values in metrics.items()
            }
    worst_reports = []
    for report, sample in zip(reports, worst_samples):
        worst = _worst(report)
        worst["bootstrap"] = {
            key: {"ci95": [float(x) for x in np.quantile(values, [0.025, 0.975])] if values else None,
                  "valid": len(values)} for key, values in sample.items()}
        worst_reports.append(worst)
    return {"overall": reports[0], "worst": worst_reports[0],
            "strata": [{"value": key, "regions": report, "worst": worst}
                       for (key, _), report, worst in zip(strata_masks[1:], reports[1:], worst_reports[1:])],
            "bootstrap_reps": bootstrap_reps, "group_count": group_count}
