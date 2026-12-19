"""ROOT feature loading and mixture sampling for the standalone runner."""
import math
import awkward as ak
import numpy as np
import uproot
from utils.expressions import evaluate_selection, selection_variables
from utils.preprocessing import derived_dependencies, derive_features, valid_values


def load_data(files, config, selection_optional=False, *, metadata=None):
    features = config['variables']['features']
    drop = features.get('drop_features', [])
    scalar = [s for s in features['scalar_branches'] if s not in drop]
    specs = [(key, size) for key, size in features['array_spec'] if key not in drop]
    derived = features.get('derived', [])
    deps = derived_dependencies(derived)
    sources = set().union(*deps.values())
    sentinels = features.get('missing_sentinels', [])
    selection = config['selection']
    selected = selection_variables(selection['mixture_1']) | selection_variables(selection['mixture_0'])
    observations = set(config['variables']['label_branches'] + config['variables']['protected_branches'] + config['variables']['observer_branches'])
    if not selection_optional and metadata is not None:
        for spec in config.get('diagnostics', {}).get('regions', {}).values():
            observations.update(selection_variables(spec))
        if config.get('controls', {}).get('shuffle_mixture_labels'):
            observations.update(config['split']['group_branches'])
    required = set(scalar) | {name for name, _ in specs} | sources
    matrix, masks, counts, mixtures = [], [], [], []
    lengths = {name: [] for name, _ in specs}
    observed = {}
    for path in files:
        with uproot.open(path) as root:
            tree = root[config['data']['tree_name']]
            available = set(tree.keys())
            have_selection = selected <= available
            names = required | (selected if have_selection else set()) | (observations & available)
            if not selection_optional:
                names |= observations | selected
            if names - available:
                raise ValueError(f'missing branches in {path}: {sorted(names - available)}')
            arrays = tree.arrays(sorted(names), library='ak', how=dict)
            count = tree.num_entries; counts.append(count)
            cols, valid = [], []
            for name in scalar:
                value = ak.to_numpy(arrays[name])
                if value.ndim != 1 or value.dtype.kind not in 'iuf': raise ValueError(f'{name} must be numeric scalar')
                cols.append(value.reshape(-1, 1)); valid.append(np.ones((count, 1), dtype=bool))
            for name, length in specs:
                original = ak.num(arrays[name], axis=1)
                lengths[name].append(ak.to_numpy(original))
                padded = ak.fill_none(ak.pad_none(arrays[name], length, axis=1, clip=True), features['pad_value'])
                cols.append(ak.to_numpy(padded)); valid.append(np.arange(length)[None, :] < ak.to_numpy(original)[:, None])
            raw = {name: ak.to_numpy(arrays[name]) for name in sources}
            for definition, (value, mask) in zip(derived, derive_features(derived, raw, sentinels, count)):
                if definition['name'] not in drop:
                    cols.append(value[:, None])
                    valid.append(mask[:, None])
            raw_x = np.concatenate(cols, axis=1)
            x = raw_x.astype(np.float32)
            matrix.append(x)
            masks.append(np.concatenate(valid, axis=1) & valid_values(raw_x, sentinels) & np.isfinite(x))
            for name in observations & available:
                observed.setdefault(name, []).append(arrays[name])
            mixture = np.full(count, -1, dtype=np.int32)
            if have_selection:
                columns = {name: ak.to_numpy(arrays[name]) for name in selected}
                if not columns:
                    columns = {'_rows': np.arange(count)}
                one = evaluate_selection(selection['mixture_1'], columns)
                zero = evaluate_selection(selection['mixture_0'], columns)
                if np.any(one & zero):
                    raise ValueError('mixture selections overlap')
                mixture[one] = 1
                mixture[zero] = 0
            mixtures.append(mixture)
    x = np.concatenate(matrix)
    mask = np.concatenate(masks)
    mixture = np.concatenate(mixtures)
    feature_names = scalar + [f'{name}_{i}' for name, length in specs for i in range(length)]
    feature_names += [d['name'] for d in derived if d['name'] not in drop]
    if metadata is not None:
        metadata['lengths'] = {k: np.concatenate(v) for k, v in lengths.items()}
        metadata['observations'] = {k: ak.concatenate(v) for k, v in observed.items() if len(v) == len(counts)}
    return x, mask, mixture, counts, feature_names


def shuffle_group_labels(mixture, keys, seed):
    groups = {}
    for i, key in enumerate(zip(*(np.asarray(c).tolist() for c in keys))):
        if mixture[i] >= 0:
            groups.setdefault(key, []).append(i)
    rows = list(groups.values())
    if any(np.any(mixture[g] != mixture[g[0]]) for g in rows):
        raise ValueError('shuffle requires one active mixture per group')
    labels = np.random.default_rng(seed).permutation([mixture[g[0]] for g in rows])
    result = mixture.copy()
    for group, label in zip(rows, labels):
        result[group] = label
    return result


class BalancedMixtureBatchSampler:
    def __init__(self, labels, batch_size, sampling='balanced', seed=0, min_per_mixture=1, sample_weights=None):
        self.labels = np.asarray(labels)
        self.weights = None if sample_weights is None else np.asarray(sample_weights, dtype=float)
        if self.weights is not None and (self.weights.shape != self.labels.shape or not np.isfinite(self.weights).all() or (self.weights <= 0).any()):
            raise ValueError('expected one finite positive weight per row')
        self.batch_size, self.sampling, self.seed = batch_size, sampling, seed
        self.min_per_mixture = min_per_mixture
        if self.labels.ndim != 1 or not np.isin(self.labels, [0, 1]).all() or set(self.labels.tolist()) != {0, 1}:
            raise ValueError('sampler requires both mixture labels')
        if type(min_per_mixture) is not int or type(batch_size) is not int or batch_size < 2 * min_per_mixture or min_per_mixture < 1:
            raise ValueError('batch too small for both mixtures')
        if sampling not in ('balanced', 'stratified'): raise ValueError('unknown sampling mode')
        if sampling == 'balanced' and batch_size % 2: raise ValueError('balanced batch size must be even')
        n0 = int((self.labels == 0).sum()); n1 = len(self.labels) - n0
        if sampling == 'balanced':
            half = batch_size // 2
            self.sizes = [(half, half)] * math.ceil(max(n0, n1) / half)
        else:
            # Spread every row over batches, repeating only a scarce mixture.
            n = max(math.ceil(len(self.labels) / batch_size),
                    math.ceil(max(n0, n1) / (batch_size - min_per_mixture)))
            n0, n1 = max(n0, n * min_per_mixture), max(n1, n * min_per_mixture)
            self.sizes = [(n0 // n + (i < n0 % n), n1 // n + (i >= n - n1 % n))
                          for i in range(n)]
        self.epoch = 0

    def __len__(self): return len(self.sizes)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch); self.epoch += 1
        pools = [np.flatnonzero(self.labels == c) for c in (0, 1)]
        streams = []
        for pool, amounts in zip(pools, zip(*self.sizes)):
            needed = sum(amounts)
            if self.weights is not None:
                weights = self.weights[pool]
                streams.append(rng.choice(pool, size=needed, replace=True, p=weights/weights.sum()))
                continue
            streams.append(np.concatenate([rng.permutation(pool) for _ in range(math.ceil(needed / len(pool)))])[:needed])
        a = b = 0
        for k0, k1 in self.sizes:
            batch = np.r_[streams[0][a:a+k0], streams[1][b:b+k1]]
            a += k0
            b += k1
            yield rng.permutation(batch).tolist()
