import numpy as np
import uproot
from sklearn.model_selection import train_test_split


def split_event_groups(files, tree_name, branches, val_ratio, seed, expected_rows,
                       labels=None, num_classes=None, pos_class=0):
    names = [name.strip() for name in branches.split(",")]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("--group_branches must contain distinct, non-empty branch names")
    keys = []
    for file in files:
        with uproot.open(file) as root:
            tree = root[tree_name]
            missing = set(names) - set(tree.keys())
            if missing:
                raise ValueError(f"Missing group branches in {file}: {sorted(missing)}")
            columns = []
            for name in names:
                try:
                    values = tree[name].array(library="np")
                except Exception as error:
                    raise ValueError(f"Group branch {name} in {file} must be scalar integers") from error
                if values.ndim != 1 or values.dtype.kind not in "iu":
                    raise ValueError(f"Group branch {name} in {file} must be scalar integers without precision loss")
                columns.append(values)
            keys.extend(zip(*(column.tolist() for column in columns)))
    if len(keys) != expected_rows:
        raise ValueError("Group key count does not match dataset rows")
    groups = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)
    if len(groups) < 2:
        raise ValueError("Group split requires at least two distinct event keys")
    group_list = list(groups.values())
    group_labels = None
    if labels is not None:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != expected_rows or num_classes is None or num_classes < 2:
            raise ValueError("Group stratification requires one class index per row and at least two classes")
        if not 0 <= pos_class < num_classes or not np.isfinite(labels).all() or not np.all(labels == np.floor(labels)) or np.any((labels < 0) | (labels >= num_classes)):
            raise ValueError("Invalid classification labels or positive class for group stratification")
        labels = labels.astype(np.int64)
        if num_classes == 2:
            group_labels = np.array([int(np.any(labels[group] == pos_class)) for group in group_list])
        else:
            group_labels = np.array([np.bincount(labels[group], minlength=num_classes).argmax() for group in group_list])
    indices = np.arange(len(group_list))
    try:
        if group_labels is not None:
            try:
                train, val = train_test_split(indices, test_size=val_ratio, random_state=seed, stratify=group_labels)
            except ValueError as error:
                print(f"[WARN] Group stratification unavailable ({error}); using random group split.")
                train, val = train_test_split(indices, test_size=val_ratio, random_state=seed)
        else:
            train, val = train_test_split(indices, test_size=val_ratio, random_state=seed)
    except ValueError as error:
        raise ValueError(f"Cannot split event groups: {error}") from error
    return (np.asarray([i for group in train for i in group_list[group]], dtype=np.int64),
            np.asarray([i for group in val for i in group_list[group]], dtype=np.int64))


def split_event_group_kfold(files, tree_name, branches, n_folds, seed, expected_rows, labels, active_mask=None):
    from sklearn.model_selection import StratifiedGroupKFold
    if type(n_folds) is not int or n_folds < 2:
        raise ValueError("n_folds must be an integer >= 2")
    names = [x.strip() for x in branches.split(",")] if isinstance(branches, str) else list(branches)
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("group branches must be distinct nonempty names")
    keys = []
    for file in files:
        with uproot.open(file) as root:
            tree = root[tree_name]
            missing = set(names) - set(tree.keys())
            if missing:
                raise ValueError(f"Missing group branches in {file}: {sorted(missing)}")
            columns = []
            for name in names:
                try:
                    values = tree[name].array(library="np")
                except Exception as error:
                    raise ValueError(f"Group branch {name} must be scalar integers") from error
                if values.ndim != 1 or values.dtype.kind not in "iu":
                    raise ValueError(f"Group branch {name} must be scalar integers")
                columns.append(values.tolist())
            keys.extend(zip(*columns))
    if len(keys) != expected_rows:
        raise ValueError("Group key count does not match dataset rows")
    labels = np.asarray(labels)
    active = np.ones(expected_rows, dtype=bool) if active_mask is None else np.asarray(active_mask)
    if labels.shape != (expected_rows,) or active.shape != (expected_rows,) or active.dtype != np.bool_:
        raise ValueError("labels and boolean active_mask must match row count")
    if not np.isin(labels[active], [0, 1]).all() or set(labels[active].tolist()) != {0, 1}:
        raise ValueError("active rows must contain both mixture labels")
    indices = np.flatnonzero(active)
    groups = {}
    group_ids = np.array([groups.setdefault(keys[i], len(groups)) for i in indices], dtype=np.int64)
    if len(groups) < n_folds or any(len(set(group_ids[labels[indices] == c])) < n_folds for c in (0, 1)):
        raise ValueError("insufficient distinct groups per mixture for requested folds")
    folds = np.full(expected_rows, -1, dtype=np.int32)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (train, val) in enumerate(splitter.split(indices, labels[indices], group_ids)):
        if set(labels[indices[train]].tolist()) != {0, 1} or set(labels[indices[val]].tolist()) != {0, 1}:
            raise ValueError("grouped stratification cannot produce both mixtures in every fold")
        folds[indices[val]] = fold
    return folds
