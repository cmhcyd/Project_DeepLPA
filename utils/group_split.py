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
