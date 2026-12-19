import numpy as np
from typing import List, Optional, Union
import uproot
import awkward as ak
import os

def _parse_keep_branches_param(param) -> Optional[List[str]]:
    """
    Parse keep_branches_param: None or "ALL" -> return None (keep all); comma-separated string -> list; already list -> return as is.
    """
    if param is None:
        return None
    if isinstance(param, list):
        return param
    s = str(param).strip()
    if s == "" or s.upper() == "ALL":
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return parts if parts else None

def _ensure_dir_for_file(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def _write_ttree(directory, tree_name, branches):
    # Older Uproot versions require types in mktree; data are written with extend.
    # Keep scalar counters as NumPy arrays for older Uproot's count comparisons.
    branches = {
        name: ak.to_numpy(values)
        if isinstance(values, ak.Array) and isinstance(ak.type(values).content, ak.types.NumpyType)
        else values
        for name, values in branches.items()
    }
    branch_types = {name: ak.type(values).content for name, values in branches.items()}
    tree = directory.mktree(tree_name, branch_types)
    if len(next(iter(branches.values()))) > 0:
        tree.extend(branches)
    return tree


def _as_list(x: Optional[Union[str, List[str]]]) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [s for s in (t.strip() for t in x) if s]
    if isinstance(x, str):
        return [s for s in (t.strip() for t in x.split(",")) if s]
    return []

def _validate_event_mask(event_mask, event_count):
    if event_mask is None:
        return None
    mask = np.asarray(event_mask)
    if mask.dtype != np.bool_ or mask.shape != (event_count,):
        raise ValueError("event_mask must be a boolean array matching the full event count")
    return mask


def _concat_tree_across_files(root_files: List[str], tree_name: str) -> ak.Array:
    arrays_per_file = []
    fields_ref = None
    for rf in root_files:
        with uproot.open(rf) as fin:
            if tree_name not in fin:
                continue
            t = fin[tree_name]
            arr = t.arrays(library="ak")
            fields = tuple(arr.fields)
            if fields_ref is None:
                fields_ref = fields
            else:
                if fields != fields_ref:
                    raise ValueError(f"Extra tree '{tree_name}' has inconsistent branches across files. Reference file: {rf}")
            arrays_per_file.append(arr)
    if not arrays_per_file:
        return None
    if len(arrays_per_file) == 1:
        return arrays_per_file[0]
    return ak.concatenate(arrays_per_file, axis=0)

def save_merged_root(output_root: str, tree_name: str, dataset,
                     task: str,
                     y_true: np.ndarray = None,
                     pred_class: np.ndarray = None,
                     pred_prob: np.ndarray = None,
                     pred_value: np.ndarray = None,
                     train_mask: np.ndarray = None,
                     keep_branches_param: str = "ALL",
                     reg_pred_name: str = "pred",
                     reg_target_names: Optional[List[str]] = None,
                     extra_trees: Optional[Union[str, List[str]]] = None,
                     event_mask: np.ndarray = None):
    """
    Write merged output: original branches of the main tree + model outputs into one ROOT file.
    Additional trees can be copied as separate trees.
    Requires dataset.root_files and dataset.file_event_counts with event order matching concatenation.
    event_mask selects main-tree events; predictions must cover the full dataset in source order.
    Extra trees are copied unchanged because their entries need not correspond to events.
    """
    root_files = list(dataset.root_files)
    file_event_counts = list(dataset.file_event_counts)
    if len(root_files) != len(file_event_counts):
        raise ValueError("dataset.root_files and dataset.file_event_counts length mismatch")

    keep_all = (str(keep_branches_param).upper() == "ALL")
    kept_fields = None
    arrays_main_per_file = []
    for rf in root_files:
        with uproot.open(rf) as fin:
            if tree_name not in fin:
                raise KeyError(f"File {rf} does not contain tree '{tree_name}'")
            t = fin[tree_name]
            if keep_all:
                fields = tuple(t.keys())
            else:
                fields = tuple(s.strip() for s in str(keep_branches_param).split(",") if s.strip())
                missing = [f for f in fields if f not in t.keys()]
                if missing:
                    raise KeyError(f"File {rf} tree '{tree_name}' missing branches: {missing}")
            if kept_fields is None:
                kept_fields = fields
            else:
                if tuple(fields) != tuple(kept_fields):
                    raise ValueError(f"Main tree '{tree_name}' kept branches inconsistent across files. File: {rf}")
            arr = t.arrays(list(kept_fields), library="ak")
            arrays_main_per_file.append(arr)

    if len(arrays_main_per_file) == 1:
        merged_main = arrays_main_per_file[0]
    else:
        merged_main = ak.concatenate(arrays_main_per_file, axis=0)

    out_branches = {name: merged_main[name] for name in kept_fields}

    N = len(merged_main)
    def _check_len(x, name):
        if x is not None and len(x) != N:
            raise ValueError(f"{name} length {len(x)} does not match event count {N}")

    _check_len(y_true, "y_true")
    _check_len(pred_class, "pred_class")
    _check_len(pred_prob, "pred_prob")
    _check_len(pred_value, "pred_value")
    _check_len(train_mask, "train_mask")

    if y_true is not None:
        y = np.asarray(y_true)
        if y.ndim == 1:
            out_branches["y_true"] = y
        elif y.ndim == 2:
            D = y.shape[1]
            if reg_target_names and len(reg_target_names) == D:
                for i, nm in enumerate(reg_target_names):
                    out_branches[str(nm)] = y[:, i]
            else:
                for i in range(D):
                    out_branches[f"y_true_{i+1}"] = y[:, i]
        else:
            raise ValueError("y_true dimensionality not supported, must be [N] or [N,D]")

    if task == "classification":
        if pred_class is not None:
            out_branches["pred_class"] = np.asarray(pred_class)
        if pred_prob is not None:
            pp = np.asarray(pred_prob)
            if pp.ndim == 1:
                out_branches["pred_prob"] = pp
            elif pp.ndim == 2:
                C = pp.shape[1]
                for i in range(C):
                    out_branches[f"pred_prob_{i+1}"] = pp[:, i]
            else:
                raise ValueError("pred_prob dimensionality not supported, must be [N] or [N,C]")
    elif task == "regression":
        if pred_value is not None:
            pv = np.asarray(pred_value)
            if pv.ndim == 1:
                out_branches[reg_pred_name] = pv
            elif pv.ndim == 2:
                Dp = pv.shape[1]
                if Dp == 1:
                    out_branches[reg_pred_name] = pv.reshape(-1)
                else:
                    for i in range(Dp):
                        out_branches[f"{reg_pred_name}_{i+1}"] = pv[:, i]
            else:
                raise ValueError("pred_value dimensionality not supported, must be [N] or [N,D]")
    if train_mask is not None:
        out_branches["is_train"] = np.asarray(train_mask).astype(np.int8)

    event_mask = _validate_event_mask(event_mask, N)
    if event_mask is not None:
        out_branches = {name: values[event_mask] for name, values in out_branches.items()}

    base, ext = os.path.splitext(output_root)
    if ext == "":
        ext = ".root"
    out_path = f"{base}{ext}"
    _ensure_dir_for_file(out_path)

    extra_tree_list = _as_list(extra_trees)
    with uproot.recreate(out_path) as fout:
        _write_ttree(fout, tree_name, out_branches)
        for et in extra_tree_list:
            if et == tree_name:
                continue
            merged_extra = _concat_tree_across_files(root_files, et)
            if merged_extra is None:
                print(f"[WARN] Extra tree '{et}' not found in any input file, skipping")
                continue
            if hasattr(merged_extra, "fields"):
                _write_ttree(fout, et, {name: merged_extra[name] for name in merged_extra.fields})
            else:
                _write_ttree(fout, et, merged_extra)
    print(f"[OK] Written merged ROOT: {out_path}")
    return out_path

def save_split_root(output_root: str, tree_name: str, dataset,
                    task: str,
                    y_true=None,
                    pred_class=None,
                    pred_prob=None,
                    pred_value=None,
                    train_mask=None,
                    keep_branches_param="ALL",
                    reg_pred_name: str = "pred",
                    reg_target_names: Optional[List[str]] = None,
                    extra_trees: Optional[Union[str, List[str]]] = None,
                    event_mask: np.ndarray = None,
                    output_suffix: str = "_pred"):
    """
    Write per input file: each output file contains the main tree (original branches + model outputs) and specified extra trees (copied as is).
    - output_root: if a directory or does not end with .root, output to that directory; if a .root path, use its parent directory.
    - output filename: <input_filename_stem>_pred.root
    - event_mask selects main-tree events in source order; extra trees are copied unchanged.
    - output_suffix overrides _pred for additional subset files.
    """
    import pathlib

    root_files = list(dataset.root_files)
    file_event_counts = list(dataset.file_event_counts)
    if len(root_files) != len(file_event_counts):
        raise ValueError("dataset.root_files and dataset.file_event_counts length mismatch")

    event_mask = _validate_event_mask(event_mask, sum(file_event_counts))

    out_root = output_root or ""
    out_path = pathlib.Path(out_root)
    if out_root.endswith(".root"):
        out_dir = out_path.parent
    else:
        out_dir = out_path if (out_root and out_path.suffix != ".root") else pathlib.Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_tree_list = _as_list(extra_trees)

    written = []
    start = 0
    for rf, n in zip(root_files, file_event_counts):
        end = start + n
        y_true_i = None if y_true is None else np.asarray(y_true)[start:end]
        pred_class_i = None if pred_class is None else np.asarray(pred_class)[start:end]
        pred_prob_i = None if pred_prob is None else np.asarray(pred_prob)[start:end]
        pred_value_i = None if pred_value is None else np.asarray(pred_value)[start:end]
        train_mask_i = None if train_mask is None else np.asarray(train_mask)[start:end]

        with uproot.open(rf) as fin:
            if tree_name not in fin:
                raise KeyError(f"File {rf} does not contain tree '{tree_name}'")
            t = fin[tree_name]

            if str(keep_branches_param).upper() == "ALL":
                keep_fields = list(t.keys())
            else:
                keep_fields = [s.strip() for s in str(keep_branches_param).split(",") if s.strip()]
                missing = [f for f in keep_fields if f not in t.keys()]
                if missing:
                    raise KeyError(f"File {rf} tree '{tree_name}' missing branches: {missing}")

            arr_main = t.arrays(keep_fields, library="ak")
            out_branches = {name: arr_main[name] for name in keep_fields}

            if y_true_i is not None:
                if y_true_i.ndim == 1:
                    out_branches["y_true"] = y_true_i
                elif y_true_i.ndim == 2:
                    D = y_true_i.shape[1]
                    if reg_target_names and len(reg_target_names) == D:
                        for i, nm in enumerate(reg_target_names):
                            out_branches[str(nm)] = y_true_i[:, i]
                    else:
                        for i in range(D):
                            out_branches[f"y_true_{i+1}"] = y_true_i[:, i]
                else:
                    raise ValueError("y_true dimensionality not supported, must be [N] or [N,D]")

            if task == "classification":
                if pred_class_i is not None:
                    out_branches["pred_class"] = pred_class_i
                if pred_prob_i is not None:
                    if pred_prob_i.ndim == 1:
                        out_branches["pred_prob"] = pred_prob_i
                    elif pred_prob_i.ndim == 2:
                        C = pred_prob_i.shape[1]
                        for i in range(C):
                            out_branches[f"pred_prob_{i+1}"] = pred_prob_i[:, i]
                    else:
                        raise ValueError("pred_prob dimensionality not supported, must be [N] or [N,C]")
            elif task == "regression":
                if pred_value_i is not None:
                    if pred_value_i.ndim == 1:
                        out_branches[reg_pred_name] = pred_value_i
                    elif pred_value_i.ndim == 2:
                        Dp = pred_value_i.shape[1]
                        if Dp == 1:
                            out_branches[reg_pred_name] = pred_value_i.reshape(-1)
                        else:
                            for i in range(Dp):
                                out_branches[f"{reg_pred_name}_{i+1}"] = pred_value_i[:, i]
                    else:
                        raise ValueError("pred_value dimensionality not supported, must be [N] or [N,D]")
            if train_mask_i is not None:
                out_branches["is_train"] = train_mask_i.astype(np.int8)

            if event_mask is not None:
                mask_i = event_mask[start:end]
                if len(arr_main) != n:
                    raise ValueError("dataset.file_event_counts does not match the input tree")
                out_branches = {name: values[mask_i] for name, values in out_branches.items()}

            stem = pathlib.Path(rf).stem
            out_file = out_dir / f"{stem}{output_suffix}.root"
            _ensure_dir_for_file(str(out_file))

            with uproot.recreate(str(out_file)) as fout:
                _write_ttree(fout, tree_name, out_branches)
                for et in extra_tree_list:
                    if et == tree_name:
                        continue
                    if et not in fin:
                        print(f"[WARN] File {rf} does not have extra tree '{et}', skipping")
                        continue
                    arr_et = fin[et].arrays(library="ak")
                    if hasattr(arr_et, "fields"):
                        branch_dict = {name: arr_et[name] for name in arr_et.fields}
                    elif isinstance(arr_et, dict):
                        branch_dict = dict(arr_et)
                    else:
                        try:
                            branch_dict = dict(arr_et)
                        except Exception:
                            branch_dict = arr_et
                    _write_ttree(fout, et, branch_dict)

            written.append(str(out_file))
        start = end

    print(f"[OK] Written per-file ROOT files: {len(written)}")
    return written


def save_extra_branches_root(output_path, tree_name, root_files, file_event_counts, extra_branches,
                             keep_branches_param="ALL", extra_trees=None, per_file=False):
    from pathlib import Path
    root_files = list(root_files)
    counts = list(file_event_counts)
    if not root_files or len(counts) != len(root_files) or any(type(n) not in (int, np.int64, np.int32) or n < 0 for n in counts):
        raise ValueError("file event counts must match input files")
    total = sum(counts)
    if not isinstance(extra_branches, dict) or not extra_branches:
        raise ValueError("extra_branches must be nonempty")
    if any(len(v) != total for v in extra_branches.values()):
        raise ValueError("extra branch length must match total entries")
    keep = _parse_keep_branches_param(keep_branches_param)
    inputs = []
    fields_ref = None
    for path, count in zip(root_files, counts):
        with uproot.open(path) as root:
            tree = root[tree_name]
            if tree.num_entries != count:
                raise ValueError(f"entry count mismatch in {path}")
            fields = list(tree.keys()) if keep is None else keep
            missing = set(fields) - set(tree.keys())
            if missing: raise ValueError(f"missing retained branches in {path}: {sorted(missing)}")
            if set(fields) & set(extra_branches): raise ValueError("extra branches collide with retained branches")
            if not per_file and fields_ref is not None and fields != fields_ref:
                raise ValueError("retained branches differ across input files")
            fields_ref = fields
            arr = tree.arrays(fields, library="ak")
            inputs.append({name: arr[name] for name in fields})
    target = Path(output_path)
    if per_file:
        directory = target.with_suffix("") if target.suffix == ".root" else target
        outputs = [directory / f"{index:04d}_{Path(path).name}" for index, path in enumerate(root_files)]
    else:
        outputs = [target]
    if len(set(map(str, outputs))) != len(outputs): raise ValueError("output filenames collide")
    inputs_resolved = {Path(path).resolve() for path in root_files}
    if any(path.resolve() in inputs_resolved for path in outputs): raise ValueError("output would overwrite input")
    if any(path.exists() for path in outputs): raise FileExistsError("output already exists")
    extra_names = _as_list(extra_trees)
    start = 0
    for idx, output in enumerate(outputs):
        if per_file:
            length = counts[idx]
            branches = dict(inputs[idx])
            branches.update({name: np.asarray(values)[start:start + length] for name, values in extra_branches.items()})
            extra_sources = [root_files[idx]]
            start += length
        else:
            branches = {name: ak.concatenate([item[name] for item in inputs]) for name in fields_ref}
            branches.update(extra_branches)
            extra_sources = root_files
        extras = {}
        for name in extra_names:
            if name == tree_name: continue
            arrays = _concat_tree_across_files(extra_sources, name)
            if arrays is None: raise ValueError(f"extra tree {name} missing")
            extras[name] = {field: arrays[field] for field in arrays.fields}
        output.parent.mkdir(parents=True, exist_ok=True)
        with uproot.create(output) as root:
            _write_ttree(root, tree_name, branches)
            for name, extra in extras.items(): _write_ttree(root, name, extra)
    return [str(path) for path in outputs] if per_file else str(outputs[0])
