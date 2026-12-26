"""Opt-in tabular classification.

Only selection.common applies across labeled inputs. Remaining selection and audit
rules apply to data.train before its internal validation split. verify_supervised_run
checks original inputs and artifacts; predictions need only the latter.
"""
from collections import Counter
from copy import deepcopy
from decimal import Decimal, ROUND_CEILING
import hashlib
import inspect
import json
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
import uproot

from .decorrelation import disco_loss
from .expressions import evaluate_selection, selection_variables, evaluate_expression, extract_expression_variables
from .weighted import compare_selections
from .preprocessing import (apply_masked_scaler, derive_features, derived_dependencies,
                            fit_masked_scaler, valid_values, validate_encoding,
                            fit_encoding, apply_encoding)
from .model_selection import validate_model_selection, selection_loss, weighted_threshold
from . import event_weights as ew
from .physics_losses import PhysicsLosses, auxiliary_names, plot_losses


def _options(obj, defaults, required=()):
    if not isinstance(obj, dict) or set(obj)-defaults.keys()-set(required) or set(required)-obj.keys():
        raise ValueError(f'unknown or missing keys: expected {sorted(set(defaults) | set(required))}')
    for k, v in defaults.items():
        obj.setdefault(k, v)
    return obj


def _names(items):
    if not isinstance(items, list) or any(not isinstance(k, str) or not k.strip() for k in items) or len(items) != len(set(items)):
        raise ValueError('expected a list of distinct nonempty names')
    return items


def _selection(rule):
    spec = {'expr': rule} if isinstance(rule, str) else rule
    selection_variables(spec)
    return spec


def validate_config(config):
    json.dumps(config, allow_nan=False)
    if ('working_point' in config and 'threshold' in config) or ('seed' in config and 'seeds' in config):
        raise ValueError('conflicting working_point/threshold or seed/seeds')
    optional = set(config) & {'seeds','working_point','threshold','diagnostics', 'optimizer', 'scheduler', 'early_stopping', 'encoding', 'model_selection', 'profile_features', 'event_weights', 'physics_losses'}
    if type(config.get('profile_features', False)) is not bool:
        raise ValueError('profile_features must be boolean')
    cfg = _options(deepcopy(config), dict(tree_name='Tree1', pos_class=1, num_classes=2, group_by=[],
        split_seed=42, seed=42, val_ratio=.2, model_class='model.MLP.MLP', model_args={},
        loss_class='torch.nn.CrossEntropyLoss', loss_args={}, batch_size=64, epochs=10, lr=.001,
        device='cpu', derived=[], missing_sentinels=[], impute='median', selection={}, audit={}, disco={}),
        {'data', 'features', 'target', 'run_dir'} | optional)
    if 'seeds' in cfg:
        seeds = cfg['seeds']
        if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError('seeds must be distinct nonnegative integers')
    if 'working_point' in cfg:
        wp = cfg['working_point']
        _options(wp, {}, ('efficiency','files') if isinstance(wp,dict) and 'files' in wp else ('efficiency',))
        if type(wp['efficiency']) not in (int,float) or not 0 < wp['efficiency'] <= 1:
            raise ValueError('working_point efficiency must be in (0,1]')
        if 'files' in wp and not _names(wp['files']): raise ValueError('empty working_point files')
    elif type(cfg.setdefault('threshold', .5)) not in (int,float) or not 0 <= cfg['threshold'] <= 1:
        raise ValueError('invalid threshold')
    data = _options(cfg['data'], dict(validation=[], test=[]), ('train',))
    for files in data.values(): _names(files)
    if not data['train'] or not _names(cfg['features']):
        raise ValueError('empty training files or features')
    _names(cfg['group_by'])
    for key in ('target', 'tree_name', 'run_dir', 'model_class','loss_class','device'):
        if not isinstance(cfg[key], str) or not cfg[key].strip(): raise ValueError(f'invalid {key}')
    for key, low in [('num_classes',2), ('batch_size',2), ('epochs',1), ('seed',0), ('split_seed',0)]:
        if type(cfg[key]) is not int or cfg[key] < low: raise ValueError(f'invalid {key}')
    if type(cfg['lr']) not in (int, float) or cfg['lr'] <= 0 or type(cfg['val_ratio']) not in (int, float) or not 0 < cfg['val_ratio'] < 1:
        raise ValueError('invalid lr or val_ratio')
    _training_controls(cfg)
    if 'encoding' in cfg: cfg['encoding'] = validate_encoding(cfg['encoding'])
    if 'model_selection' in cfg: cfg['model_selection'] = validate_model_selection(cfg['model_selection'])
    if not isinstance(cfg['missing_sentinels'], list) or any(type(v) not in (float,int) for v in cfg['missing_sentinels']):
        raise ValueError('missing_sentinels must be numeric')
    disco_defaults = {'protected': [], 'subset': cfg['pos_class'], 'lambda': 0.,
                      'score_class': cfg['pos_class'], 'max_samples': 512, 'mode': 'joint'}
    if 'weights' in cfg['disco']: disco_defaults['weights'] = None
    d = _options(cfg['disco'], disco_defaults)
    if type(d['lambda']) not in (int, float) or d['lambda'] < 0 or d['mode'] not in ('joint', 'per_variable') or type(d['max_samples']) is not int or d['max_samples'] < 4:
        raise ValueError('invalid DisCo lambda, mode or sample cap')
    if not _names(d['protected']) and d['lambda']: raise ValueError('missing DisCo protected columns')
    if 'weights' in d:
        w = d['weights']
        if d['mode'] != 'per_variable' or not isinstance(w, list) or len(w) != len(d['protected']) or any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in w) or not any(w):
            raise ValueError('DisCo weights require per_variable mode and one finite nonnegative weight per protected column, with positive sum')
    subset = d['subset']
    classes = subset if isinstance(subset, list) else [subset]
    if subset in ('each', 'all'): classes = [cfg['pos_class']]
    if not classes or any(type(c) is not int or not 0 <= c < cfg['num_classes'] for c in classes+[cfg['pos_class'], d['score_class']]) or len(set(classes)) != len(classes):
        raise ValueError('invalid class or subset')
    audit = _options(cfg['audit'], dict(group_by=[], forbid=[], mapping=None))
    _names(audit['group_by'])
    if not isinstance(audit['forbid'], list): raise ValueError('audit.forbid must be a list')
    audit['forbid'] = [_selection(s) for s in audit['forbid']]
    if not isinstance(cfg['selection'], dict) or cfg['selection'].keys()-{'train','eval_only','exclude','common'}:
        raise ValueError('invalid selection roles')
    cfg['selection'] = {k: _selection(v) for k, v in cfg['selection'].items()}
    if audit['mapping'] is not None:
        mapping = _options(audit['mapping'], {}, ('file','source','tag'))
        for key in _names([mapping['source'], mapping['tag']]):
            if key not in audit['group_by']: audit['group_by'].append(key)
    blocked = {cfg['target'], *cfg['group_by'], *d['protected'], *audit['group_by']}
    if 'physics_losses' in cfg:
        blocked.update(auxiliary_names(cfg['physics_losses']))
    if 'event_weights' in cfg:
        ew.validate_weights(cfg)
        for columns in ew.input_columns(cfg).values():
            blocked.update(columns)
    region = cfg.get('model_selection', {}).get('region')
    if region:
        if region['column'] in {cfg['target'], *cfg['group_by'], *audit['group_by']}:
            raise ValueError('model selection region cannot use target or group keys')
        blocked.add(region['column'])
    deps = derived_dependencies(cfg['derived'])
    raw = set(cfg['features'])-deps.keys()
    for sources in deps.values(): raw.update(sources)
    if blocked & (raw | deps.keys()): raise ValueError('feature overlaps restricted branch or derived dependency')
    if 'seeds' in cfg: del cfg['seed']
    if 'diagnostics' in cfg:
        diag = _options(cfg['diagnostics'], dict(group_by=[], weight='1', roles=['test'], before=None),
                        ('variable','bins','regions'))
        _names(diag['group_by'])
        if not _names(diag['roles']) or set(diag['roles'])-{'train','validation','test','calibrate','eval_only'}:
            raise ValueError('invalid diagnostic roles')
        if not isinstance(diag['regions'],dict) or not diag['regions']:
            raise ValueError('expected named diagnostic regions')
        diag['regions'] = {k:_selection(v) for k,v in diag['regions'].items()}
        if diag['before'] is not None: diag['before'] = _selection(diag['before'])
        bins = np.asarray(diag['bins'],float)
        if bins.ndim != 1 or len(bins)<2 or not (np.diff(bins)>0).all(): raise ValueError('invalid bin edges')
    return cfg


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _read(cfg):
    audit = cfg['audit']
    keys = {cfg['target'], *cfg['group_by'], *_raw_features(cfg)}
    train_keys = {cfg['target'], *audit['group_by']}
    for name, rule in cfg['selection'].items():
        (keys if name == 'common' else train_keys).update(selection_variables(rule))
    for rule in audit['forbid']: train_keys.update(selection_variables(rule))
    diagnostics = set()
    requested = set()
    if 'diagnostics' in cfg:
        diag = cfg['diagnostics']
        requested.update(diag['roles'])
        if 'eval_only' in requested: requested.add('train')
        if 'validation' in requested and not cfg['data']['validation']: requested.add('train')
        diagnostics.update(diag['group_by'])
        for expr in ('weight','variable'): diagnostics.update(extract_expression_variables(diag[expr]))
        for spec in diag['regions'].values(): diagnostics.update(selection_variables(spec))
        if diag['before'] is not None: diagnostics.update(selection_variables(diag['before']))
    protected = set(cfg['disco']['protected']) if cfg['disco']['lambda'] else set()
    if 'physics_losses' in cfg:
        protected.update(auxiliary_names(cfg['physics_losses']))
    region = cfg.get('model_selection', {}).get('region')
    selection_keys = {region['column']} if region else set()
    by_role = ew.input_columns(cfg) if 'event_weights' in cfg else {}
    weight_columns = set().union(*by_role.values())
    weight_only = weight_columns - keys - train_keys - protected - selection_keys - diagnostics
    columns = keys | diagnostics | protected | selection_keys | weight_columns
    parts = {k: [] for k in columns | train_keys}
    train_parts = {k: [] for k in train_keys}
    files, roles, entries, file_ids = [], [], [], []
    fingerprints = []
    seen = set()
    for role in ('train', 'validation', 'test', 'calibrate'):
        paths = cfg.get('working_point', {}).get('files', []) if role == 'calibrate' else cfg['data'][role]
        for name in paths:
            path = Path(name).resolve(strict=True)
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            if identity in seen: raise ValueError('duplicate or overlapping input files')
            seen.add(identity)
            fingerprints.append(dict(role=role, path=str(path), sha256=_sha256(path)))
            with uproot.open(path) as f:
                tree = f[cfg['tree_name']]
                n = tree.num_entries
                required = keys.copy()
                required.update(by_role.get(role, ()))
                if role == 'train': required.update(protected | train_keys)
                if role == 'validation' or (role == 'train' and not cfg['data']['validation']): required.update(selection_keys)
                if role in requested: required.update(diagnostics)
                for k in required:
                    if k not in tree: raise ValueError(f'missing column {k} in {path}')
                    col = tree[k].array(library='np')
                    if col.ndim != 1 or col.dtype.kind not in 'iufb': raise ValueError(f'expected scalar numeric {k}')
                    if parts[k]:
                        first = parts[k][0][1]
                        if (k not in weight_only and np.result_type(first, col).kind == 'f'
                                and (col.dtype.kind in 'iu' or first.dtype.kind in 'iu')):
                            raise ValueError(f'incompatible integer types for {k}')
                    parts[k].append((len(files), col))
                    if role == 'train' and k in train_keys: train_parts[k].append(col)
            if path.stat().st_ctime_ns != stat.st_ctime_ns:
                raise ValueError(f'input changed while reading: {path}')
            entries.append(np.arange(n)); file_ids.append(np.full(n,len(files)))
            files.append(str(path)); roles.append(np.full(n, role, dtype='U10'))
    cols = {}
    for k in columns:
        chunks = parts[k]
        if not chunks: raise ValueError(f'no input for required column {k}')
        present = dict(chunks)
        # Role-specific columns have no consumers outside the requested input roles.
        if len(present) == len(entries):
            cols[k] = np.concatenate(list(present.values()))
        else:
            cols[k] = np.ma.concatenate([present[i] if i in present else np.ma.masked_all(len(entry), dtype=chunks[0][1].dtype)
                                         for i,entry in enumerate(entries)])
    training = {k:np.concatenate(v) for k,v in train_parts.items()}
    for name in audit['group_by']:
        if training[name].dtype.kind not in 'iub': raise ValueError(f'{name} must be integer')
    for name in [cfg['target'], *cfg['group_by'], *cfg.get('diagnostics',{}).get('group_by',[])]:
        if cols[name].dtype.kind not in 'iub': raise ValueError(f'{name} must be integer')
    identity = dict(files=files, file_id=np.concatenate(file_ids), entry=np.concatenate(entries))
    return cols, training, np.concatenate(roles), identity, fingerprints


def _mapped_roles(mapping, cols, fingerprints):
    path = Path(mapping['file']).resolve(strict=True)
    stat = path.stat()
    fingerprints.append(dict(role='mapping', path=str(path), sha256=_sha256(path)))
    rows = json.loads(path.read_text())
    if stat.st_ctime_ns != path.stat().st_ctime_ns: raise ValueError(f'mapping changed while reading: {path}')
    if not isinstance(rows, list): raise ValueError('expected mapping records')
    table = {}
    for row in rows:
        _options(row, {}, ('source','tag','role'))
        key = row['source'], row['tag']
        if any(type(i) is not int for i in key) or key in table or row['role'] not in ('train','eval_only','exclude','unknown'):
            raise ValueError('invalid or duplicate source/tag mapping')
        table[key] = row['role']
    return np.array([table.get(k, 'unknown') for k in zip(cols[mapping['source']].tolist(), cols[mapping['tag']].tolist())])


def _partition(cfg, cols, pool, initial, run, fingerprints, *, split=True):
    audit, selection = cfg['audit'], cfg['selection']
    y = cols[cfg['target']]
    roles = initial.copy()
    source = initial == 'train'
    candidates = roles[source]
    if 'train' in selection:
        candidates[~evaluate_selection(selection['train'], pool)] = 'exclude'
    if 'eval_only' in selection:
        candidates[evaluate_selection(selection['eval_only'], pool)] = 'eval_only'
    if audit['mapping']:
        mapped = _mapped_roles(audit['mapping'], pool, fingerprints)
        candidates[(candidates != 'exclude') & (mapped == 'eval_only')] = 'eval_only'
        candidates[mapped == 'unknown'] = 'unknown'
        candidates[mapped == 'exclude'] = 'exclude'
    if 'exclude' in selection:
        candidates[evaluate_selection(selection['exclude'], pool)] = 'exclude'
    roles[source] = candidates
    if 'common' in selection:
        roles[~evaluate_selection(selection['common'], cols)] = 'exclude'
    fields = list(dict.fromkeys([*audit['group_by'], cfg['target']]))
    def cross(categories):
        counts = Counter(zip(categories[source].tolist(), *(pool[k].tolist() for k in fields)))
        return [dict(role=k[0], values=list(k[1:]), count=v) for k,v in sorted(counts.items())]
    report = dict(fields=fields, before=cross(initial), after=cross(roles), unknown_count=int((roles=='unknown').sum()))
    report['scope'] = 'data.train'
    violations = [int(((roles[source] == 'train') & evaluate_selection(rule, pool)).sum()) for rule in audit['forbid']]
    report['forbid_counts'] = violations
    (run/'audit.json').write_text(json.dumps(report, indent=2))
    if any(violations): raise ValueError(f'forbidden training rows: {violations}')
    keys = list(zip(*(cols[k].tolist() for k in cfg['group_by']))) if cfg['group_by'] else range(len(y))
    assigned, training = {}, {}
    for i, (key, role) in enumerate(zip(keys, roles)):
        if role == 'exclude': continue
        identity = (initial[i], role)
        if assigned.setdefault(key, identity) != identity: raise ValueError('event overlap between roles')
        if role == 'train': training.setdefault(key, []).append(i)
    if not split:
        report.update(final=cross(roles), final_counts=dict(Counter(roles.tolist())))
        (run/'audit.json').write_text(json.dumps(report, indent=2))
        return roles
    if not cfg['data']['validation']:
        _, val = train_test_split(list(training), test_size=cfg['val_ratio'], random_state=cfg['split_seed'])
        for key in val: roles[training[key]] = 'validation'
    if not (roles == 'validation').any() or (roles == 'train').sum() < 2: raise ValueError('empty validation or insufficient training rows')
    if set(y[roles == 'train'].tolist()) != set(range(cfg['num_classes'])):
        raise ValueError('training must contain every class and no unknown labels')
    if not np.isin(y[np.isin(roles, ['validation','test','calibrate'])], np.arange(cfg['num_classes'])).all():
        raise ValueError('invalid validation/test/calibration labels')
    if 'working_point' in cfg:
        role = 'calibrate' if 'files' in cfg['working_point'] else 'validation'
        if not ((roles == role) & (y == cfg['pos_class'])).any():
            raise ValueError(f'no pos_class in {role} for working point')
    report.update(final=cross(roles), final_counts=dict(Counter(roles.tolist())))
    (run/'audit.json').write_text(json.dumps(report, indent=2))
    return roles


def feature_matrix(cfg, cols):
    sentinels = cfg['missing_sentinels']
    derived = cfg['derived']
    computed = dict(zip((d['name'] for d in derived), derive_features(derived, cols, sentinels, len(next(iter(cols.values()))))))
    values, masks = zip(*(computed[k] if k in computed else (cols[k], valid_values(cols[k], sentinels)) for k in cfg['features']))
    return np.column_stack(values), np.column_stack(masks)


class SubsetDisco:
    def __init__(self, spec, labels, protected, seed):
        self.spec = spec
        self.generator = torch.Generator().manual_seed(seed)
        self.groups = []
        subset = spec['subset']
        if subset == 'each': groups = [[int(c)] for c in np.unique(labels)]
        elif subset == 'all': groups = [np.unique(labels).tolist()]
        else: groups = [subset if isinstance(subset, list) else [subset]]
        for classes in groups:
            if spec.get('mode', 'joint') == 'per_variable':
                weights = np.asarray(spec.get('weights', [1.] * protected.shape[1]), dtype=float)
                weights = weights / weights.max()
                weights = weights / weights.sum()
                columns = []
                selected = np.isin(labels, classes)
                for j, weight in enumerate(weights):
                    x = protected[selected & np.isfinite(protected[:, j]), j]
                    if weight and not len(x):
                        raise ValueError(f'no valid training values for protected {spec["protected"][j]} in classes {classes}')
                    center = float(x.mean()) if len(x) else 0.
                    scale = float(x.std()) if len(x) else 0.
                    columns.append(dict(name=spec['protected'][j], weight=float(weight), count=len(x),
                                        center=center, scale=scale or 1., constant=bool(len(x) and scale == 0)))
                self.groups.append(dict(classes=classes, variables=columns))
                continue
            x = protected[np.isin(labels, classes) & np.isfinite(protected).all(1)]
            if not len(x): raise ValueError(f'no valid training protected rows for classes {classes}')
            std = x.std(0)
            std[std == 0] = 1.
            self.groups.append(dict(classes=classes, center=x.mean(0).tolist(), scale=std.tolist(), count=len(x)))
        self.reset()

    def reset(self):
        self.rows = [0]*len(self.groups)
        self.variable_rows = [[0]*len(group['variables']) for group in self.groups] if self.spec.get('mode', 'joint') == 'per_variable' else []
        self.penalty_sum = self.classification_sum = 0.

    def term(self, logits, labels, values):
        score = logits.softmax(1)[:, self.spec['score_class']]
        terms = []
        for i, group in enumerate(self.groups):
            if self.spec.get('mode', 'joint') == 'per_variable':
                group_term = score[:0].sum()
                for j, variable in enumerate(group['variables']):
                    if not variable['weight'] or variable['constant']: continue
                    selected = torch.isin(labels, labels.new_tensor(group['classes'])) & torch.isfinite(values[:, j]) & torch.isfinite(score)
                    z = values[selected, j].double()
                    if len(z) < 4: continue
                    z = (z-variable['center']) / variable['scale']
                    cap = self.spec['max_samples']
                    self.variable_rows[i][j] += min(len(z), cap)
                    self.rows[i] += min(len(z), cap)
                    group_term = group_term + variable['weight'] * disco_loss(score[selected], z, max_samples=cap, generator=self.generator)
                terms.append(group_term)
                continue
            selected = torch.isin(labels, labels.new_tensor(group['classes'])) & torch.isfinite(values).all(1)
            z = values[selected].double()
            if len(z) < 4: continue
            z = (z-z.new_tensor(group['center'])) / z.new_tensor(group['scale'])
            cap = self.spec['max_samples']
            self.rows[i] += min(len(z), cap)
            terms.append(disco_loss(score[selected], z, max_samples=cap, generator=self.generator))
        return torch.stack(terms).mean() if terms else score[:0].sum()

    def __call__(self, loss, logits, labels, values):
        term = self.term(logits, labels, values)
        self.classification_sum += loss.item()*len(labels)
        self.penalty_sum += term.item()*len(labels)
        return loss + self.spec['lambda']*term


def _construct(cls, options, **dimensions):
    if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
        raise ValueError('expected a torch module')
    if not isinstance(options, dict) or options.keys()-inspect.signature(cls).parameters.keys() or options.keys() & dimensions.keys():
        raise ValueError(f'unknown or conflicting arguments for {cls.__name__}')
    return cls(**dimensions, **options)


def _model(cfg, import_class, in_dim=None):
    args = cfg['model_args']
    if cfg['model_class'] == 'model.MLP.MLP' and isinstance(args, dict):
        args = {'hidden_dim':32, **args}
    return _construct(import_class(cfg['model_class']), args, in_dim=in_dim if in_dim is not None else len(cfg['features']),
                      num_classes=cfg['num_classes'], task='classification')


@torch.no_grad()
def _logits(model, x, device, batch):
    model.eval()
    return torch.cat([model(t.to(device)).cpu() for t in torch.from_numpy(x).split(batch)])


def _training_controls(cfg, parameters=None):
    optimizers = {name: getattr(torch.optim, name) for name in ('Adam', 'AdamW', 'SGD')}
    schedulers = {name: getattr(torch.optim.lr_scheduler, name) for name in ('StepLR', 'ReduceLROnPlateau')}
    optimizer_spec = cfg.get('optimizer', {'name': 'Adam', 'args': {}})
    scheduler_spec = cfg.get('scheduler')
    def options(spec, choices, forbidden):
        if not isinstance(spec, dict) or set(spec) - {'name', 'args'} or not isinstance(spec.get('name'), str) or spec['name'] not in choices:
            raise ValueError('invalid training control specification')
        args = spec.get('args', {})
        cls = choices[spec['name']]
        if not isinstance(args, dict) or args.keys() & forbidden or args.keys() - inspect.signature(cls).parameters.keys():
            raise ValueError('invalid training control arguments')
        return cls, args
    opt_cls, opt_args = options(optimizer_spec, optimizers, {'params', 'lr'})
    early = cfg.get('early_stopping')
    if early is not None:
        if not isinstance(early, dict) or set(early) - {'patience', 'min_delta'} or 'patience' not in early:
            raise ValueError('invalid early_stopping')
        if type(early['patience']) is not int or early['patience'] < 1 or type(early.get('min_delta', 0)) not in (int, float) or early.get('min_delta', 0) < 0:
            raise ValueError('invalid early_stopping patience or min_delta')
    try:
        optimizer = opt_cls(parameters if parameters is not None else [torch.nn.Parameter(torch.zeros(1))], lr=cfg['lr'], **opt_args)
        scheduler = None
        if scheduler_spec is not None:
            cls, args = options(scheduler_spec, schedulers, {'optimizer'})
            if cls is schedulers['StepLR'] and (type(args.get('step_size')) is not int or args['step_size'] < 1):
                raise ValueError('StepLR step_size must be a positive integer')
            if cls is schedulers['ReduceLROnPlateau'] and args.get('mode', 'min') != 'min':
                raise ValueError('ReduceLROnPlateau must minimize validation loss')
            if 'gamma' in args and (type(args['gamma']) not in (int, float) or args['gamma'] <= 0):
                raise ValueError('scheduler gamma must be positive')
            if cls is schedulers['ReduceLROnPlateau'] and (type(args.get('patience', 10)) is not int or args.get('patience', 10) < 0):
                raise ValueError('scheduler patience must be a nonnegative integer')
            scheduler = cls(optimizer, **args)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid training control: {exc}') from exc
    return optimizer, scheduler


def _fit(cfg, x, labels, cols, roles, run, epoch_fn, import_class, weights=None):
    train, val = roles == 'train', roles == 'validation'
    seed, device, spec = cfg['seed'], cfg['device'], cfg['disco']
    torch.manual_seed(seed)
    model = _model(cfg, import_class, x.shape[1]).to(device)
    args = deepcopy(cfg['loss_args'])
    if not isinstance(args, dict): raise ValueError('loss_args must be an object')
    if 'weight' in args:
        weight = torch.tensor(args['weight'], dtype=torch.float32)
        if weight.shape != (cfg['num_classes'],) or not (weight > 0).all(): raise ValueError('invalid class weights')
        args['weight'] = weight
    weighted_train = weights is not None and not np.all(weights['train'] == 1)
    weighted_validation = weights is not None and not np.all(weights['validation'] == 1)
    loss_class = import_class(cfg['loss_class'])
    if weighted_train or weighted_validation:
        if args.get('reduction', 'mean') != 'mean':
            raise ValueError('event weights require mean reduction')
    if weighted_train:
        args['reduction'] = 'none'
    criterion = _construct(loss_class, args).to(device)
    val_criterion = criterion
    if weighted_validation != weighted_train:
        val_args = dict(args, reduction='none' if weighted_validation else 'mean')
        val_criterion = _construct(loss_class, val_args).to(device)
    tensors = [torch.from_numpy(x[train]), torch.tensor(labels[train], dtype=torch.long)]
    penalty = None
    if spec['lambda']:
        protected = np.column_stack([cols[k][train] for k in spec['protected']]).astype(float)
        protected[~valid_values(protected, cfg['missing_sentinels'])] = np.nan
        penalty = SubsetDisco(spec, labels[train], protected, seed)
        tensors.append(torch.from_numpy(protected))
    physics = None
    if 'physics_losses' in cfg:
        physics = PhysicsLosses(cfg, cols, train)
        tensors.append(torch.arange(len(tensors[0])))
    if weighted_train:
        tensors.append(torch.from_numpy(weights['train']))
    if weighted_validation:
        val_weights = torch.as_tensor(weights['validation'], device=device)
    # Merge a final singleton into the preceding batch for BatchNorm.
    n, size = len(tensors[0]), cfg['batch_size']
    rng = torch.Generator().manual_seed(seed)
    optimizer, scheduler = _training_controls(cfg, model.parameters())
    history, best = [], float('inf')
    early, reference, stale = cfg.get('early_stopping'), float('inf'), 0
    selection = cfg.get('model_selection')
    selected_val = np.ones(val.sum(), dtype=bool)
    if selection and selection.get('region'):
        region = selection['region']
        values = cols[region['column']][val]
        selected_val = np.asarray(valid_values(values, cfg['missing_sentinels']) &
                                  (values >= region['low']) & (values < region['high']), dtype=bool)
    validation_labels = torch.as_tensor(labels[val], dtype=torch.long, device=device)
    if selection:
        metric_labels = labels[val][selected_val]
        metric_weights = weights['selection'][selected_val] if weights is not None else None
        metric_groups = None
        if weights is not None and cfg['event_weights']['evaluation_unit'] == 'event':
            if not selected_val.any(): raise ValueError('empty model selection region')
            ids = ew.group_ids(cfg, cols, val)
            included, metric_groups = np.unique(ids[selected_val], return_inverse=True)
            metric_labels = ew.constant_per_event(labels[val], ids)[included]
            metric_weights = ew.constant_per_event(weights['selection'], ids)[included]
    stop_reason = 'epoch_budget'
    for epoch in range(cfg['epochs']):
        batches = list(torch.randperm(n, generator=rng).split(size))
        if len(batches[-1]) == 1: batches[-2:] = [torch.cat(batches[-2:])]
        loader = DataLoader(TensorDataset(*tensors), batch_sampler=batches)
        if penalty: penalty.reset()
        if physics: physics.reset()
        options = {}
        if weighted_train: options['weighted'] = True
        if physics: options['physics'] = physics
        loss, acc = epoch_fn(model, loader, optimizer, criterion, device, 'classification', penalty=penalty,
                             **options)
        logits = _logits(model, x[val], device, size)
        validation = (ew.classification_loss(val_criterion, logits.to(device), validation_labels, val_weights)
                      if weighted_validation else val_criterion(logits.to(device), validation_labels)).item()
        if not np.isfinite([loss, validation]).all(): raise ValueError('nonfinite training or validation loss')
        metric = validation
        if selection:
            positive_scores = logits.softmax(1)[:, cfg['pos_class']].numpy()[selected_val]
            if metric_groups is not None:
                positive_scores = ew.max_per_event(metric_groups, positive_scores)
            metric = selection_loss(positive_scores, metric_labels, cfg['pos_class'], selection, metric_weights)
        if not np.isfinite(metric): raise ValueError('nonfinite model selection loss')
        history.append(dict(epoch=epoch+1, loss=loss, accuracy=acc, validation_loss=validation, lr=optimizer.param_groups[0]['lr'],
            classification_loss=penalty.classification_sum/n if penalty else loss,
            penalty_loss=penalty.penalty_sum/n if penalty else 0., penalty_rows=sum(penalty.rows) if penalty else 0,
            penalty_rows_by_group=penalty.rows if penalty else []))
        if selection: history[-1]['selection_loss'] = metric
        if physics:
            history[-1]['classification_loss'] = physics.classification_sum/n
            history[-1]['physics_losses'] = {k:v/n for k,v in physics.sums.items()}
        if penalty and penalty.variable_rows:
            history[-1]['penalty_rows_by_variable'] = [row[:] for row in penalty.variable_rows]
        if metric < best:
            best, best_epoch = metric, epoch+1
            torch.save(model.state_dict(), run/'model.pt')
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau): scheduler.step(validation)
            else: scheduler.step()
        if early is not None:
            if metric < reference - early.get('min_delta', 0): reference, stale = metric, 0
            else: stale += 1
            if stale >= early['patience']:
                stop_reason = 'early_stopping'
                break
    if physics:
        plot_losses(history,cfg,run/'losses.png')
    model.load_state_dict(torch.load(run/'model.pt', map_location=device, weights_only=True))
    scores = _logits(model, x, device, size).softmax(1).numpy()
    return scores, dict(best_epoch=best_epoch, history=history, disco_groups=penalty.groups if penalty else [],
                        stop_reason=stop_reason, budget_exhausted_best_last=stop_reason == 'epoch_budget' and best_epoch == len(history))


def lock_threshold(cfg, scores, labels, roles, weights=None, cols=None):
    if 'working_point' not in cfg:
        return dict(source='fixed', threshold=cfg['threshold'], comparison='>=')
    wp = cfg['working_point']
    source = 'calibrate' if 'files' in wp else 'validation'
    mask = roles == source
    target, reference = labels[mask], scores[mask]
    if weights is not None and cfg['event_weights']['evaluation_unit'] == 'event':
        target, reference, grouped = ew.event_view(ew.group_ids(cfg, cols, mask), target, reference, {'w': weights})
        weights = grouped['w']
    positive = target == cfg['pos_class']
    reference = reference[positive]
    if not len(reference) or not np.isfinite(reference).all():
        raise ValueError('missing or nonfinite working point scores')
    if weights is None:
        rank = int((Decimal(str(wp['efficiency'])) * len(reference)).to_integral_value(rounding=ROUND_CEILING))
        threshold = np.partition(reference, -rank)[-rank]
    else:
        weights = weights[positive]
        threshold = weighted_threshold(reference, weights, wp['efficiency'])
    return dict(source=source, comparison='>=', ties='include all', threshold=float(threshold),
                reference_count=len(reference), requested_efficiency=wp['efficiency'],
                ties_at_threshold=int((reference == threshold).sum()),
                achieved_efficiency=float(np.average(reference >= threshold, weights=weights)))


def _diagnostics(cfg, cols, roles, selected):
    spec = cfg['diagnostics']
    requested = np.isin(roles, spec['roles'])
    cols = {k: v[requested] for k,v in cols.items()}
    roles, selected = roles[requested], selected[requested]
    def vector(name):
        return np.broadcast_to(evaluate_expression(spec[name], cols, float_arithmetic=name=='weight'), roles.shape)
    values, weights = vector('variable'), vector('weight')
    before = np.ones(len(roles), bool) if spec['before'] is None else evaluate_selection(spec['before'], cols)
    groups = {}
    for i in range(len(roles)):
        key = (str(roles[i]), *(int(cols[k][i]) for k in spec['group_by']))
        groups.setdefault(key, []).append(i)
    if not groups: raise ValueError('no rows in requested diagnostic roles')
    rows = []
    for name, region in spec['regions'].items():
        mask = evaluate_selection(region, cols)
        for (role,*period), idx in groups.items():
            keys = list(zip(*(cols[k][idx].tolist() for k in cfg['group_by']))) if cfg['group_by'] else None
            result = compare_selections(values[idx], spec['bins'], (mask & before)[idx], (mask & selected)[idx],
                                        weights=weights[idx], event_keys=keys)
            rows.append(dict(region=name, role=role, group=period, **result))
    return dict(group_by=spec['group_by'], event_keys=cfg['group_by'], rows=rows)


def _provenance():
    root = Path(__file__).resolve().parents[1]
    sources = [root/'main.py'] + [p for folder in ('model','utils','strategy') for p in (root/folder).rglob('*.py')]
    hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}
    head = dirty = None
    if (root/'.git').exists() and shutil.which('git'):
        def git(*args):
            result = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True)
            return result.stdout.strip() if result.returncode == 0 else None
        head = git('rev-parse','HEAD')
        status = git('status','--porcelain','--',*hashes)
        if status is not None: dirty = bool(status)
    return dict(python=platform.python_version(), system=platform.platform(), numpy=np.__version__,
                torch=torch.__version__, uproot=uproot.__version__, git_head=head, source_dirty=dirty,
                source_sha256=hashes)


def run_classifier(config, epoch_fn, import_class):
    cfg = validate_config(config)
    run = Path(cfg['run_dir'])
    cols, pool, initial, identity, fingerprints = _read(cfg)
    run.mkdir(parents=True, exist_ok=False)
    roles = _partition(cfg, cols, pool, initial, run, fingerprints)
    return _train_partition(cfg, cols, initial, identity, fingerprints, roles, run, epoch_fn, import_class)


def _train_partition(cfg, cols, initial, identity, fingerprints, roles, run, epoch_fn, import_class):
    weights = ew.fit_weights(cfg, cols, roles) if 'event_weights' in cfg else None
    x, mask = feature_matrix(cfg, cols)
    train = roles == 'train'
    labels = cols[cfg['target']]
    scaler = (fit_encoding(x[train], mask[train], labels[train], cfg['encoding'], impute=cfg['impute'])
              if 'encoding' in cfg else fit_masked_scaler(x[train], mask[train], cfg['impute']))
    np.savez(run/'scaler.npz', **scaler)
    scaler_sha256 = _sha256(run/'scaler.npz')
    normalized = apply_encoding(x, mask, scaler) if 'encoding' in cfg else apply_masked_scaler(x, mask, scaler)
    keys = {f'group_{k}':cols[k] for k in cfg['group_by']}
    np.savez(run/'splits.npz', **identity, **keys, source_role=initial, role=roles, target=labels)
    split_sha256 = _sha256(run/'splits.npz')
    members, predictions = [], []
    for seed in cfg.get('seeds', [cfg.get('seed')]):
        folder = run/f'seed_{seed}' if 'seeds' in cfg else run
        if folder != run: folder.mkdir()
        probabilities, stats = _fit(dict(cfg, seed=seed), normalized, labels, cols, roles, folder, epoch_fn, import_class, weights)
        if 'physics_losses' in cfg:
            stats['loss_plot_sha256'] = _sha256(folder/'losses.png')
        predictions.append(probabilities)
        members.append(dict(seed=seed, model=str((folder/'model.pt').relative_to(run)),
                            sha256=_sha256(folder/'model.pt'), **stats))
    scores = np.mean(predictions, axis=0)
    score = scores[:, cfg['pos_class']]
    wp = lock_threshold(cfg, score, labels, roles, weights.get('calibration') if weights else None, cols)
    selected = score >= wp['threshold']
    np.savez(run/'predictions.npz', probabilities=scores, score=score, selected=selected)
    info = dict(ensemble='mean_softmax', members=members, working_point=wp)
    if weights:
        ew.save_report(cfg, cols, roles, score, selected, weights, run)
        info['weight_artifacts'] = {name: _sha256(run/name) for name in ('weights.json','weights.png')}
    if cfg.get('profile_features'):
        from .feature_profile import profile_features
        info['feature_profile'] = profile_features(x[train], mask[train], cfg['features'])
    if len(members) == 1: info.update(stats)
    info.update(config=cfg, counts=dict(Counter(roles.tolist())), torch_version=torch.__version__)
    info.update(environment=_provenance(), raw_features=_raw_features(cfg), inputs=identity['files'],
                input_fingerprints=fingerprints, split_sha256=split_sha256,
                preprocessing=dict(path='scaler.npz', sha256=scaler_sha256, fit_role='train', impute=cfg['impute']), audit='audit.json')
    if cfg['audit']['mapping']:
        info['mapping_sha256'] = fingerprints[-1]['sha256']
    if 'diagnostics' in cfg:
        report = _diagnostics(cfg, cols, roles, selected)
        (run/'diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (run/'manifest.json').write_text(json.dumps(info, indent=2, allow_nan=False))
    return dict(run_dir=str(run), counts=info['counts'], working_point=wp,
                best_epoch=info.get('best_epoch', [m['best_epoch'] for m in members]))


def verify_supervised_run(run_dir, *, artifacts_only=False):
    """Validate against the saved manifest; offline inference needs only scaler and models."""
    run = Path(run_dir)
    manifest = json.loads((run/'manifest.json').read_text())
    def check(path, expected, role):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f'{role} fingerprint mismatch or missing: {path}')
    if not artifacts_only:
        if not manifest.get('input_fingerprints'): raise ValueError('missing input fingerprints')
        for item in manifest['input_fingerprints']:
            check(Path(item['path']), item['sha256'], item['role'])
        check(run/'splits.npz', manifest['split_sha256'], 'split')
        for name, digest in manifest.get('weight_artifacts', {}).items():
            check(run/name, digest, 'weight report')
    check(run/'scaler.npz', manifest['preprocessing'].get('sha256'), 'scaler')
    if not manifest.get('members'): raise ValueError('missing models')
    for member in manifest['members']:
        check(run/member['model'], member.get('sha256'), 'model')
        if not artifacts_only and 'loss_plot_sha256' in member:
            check((run/member['model']).with_name('losses.png'), member['loss_plot_sha256'], 'loss plot')
    return manifest


def predict_supervised_members(run_dir, columns, device='cpu'):
    from main import import_class
    run = Path(run_dir)
    manifest = verify_supervised_run(run, artifacts_only=True)
    cfg = manifest['config']
    x, mask = feature_matrix(cfg, columns)
    with np.load(run/'scaler.npz') as scaler:
        x = apply_encoding(x, mask, scaler) if 'encoding' in cfg else apply_masked_scaler(x, mask, scaler)
    model = _model(cfg, import_class, x.shape[1]).to(device)
    predictions = []
    for member in manifest['members']:
        model.load_state_dict(torch.load(run/member['model'], map_location=device, weights_only=True))
        predictions.append(_logits(model, x, device, cfg['batch_size']).softmax(1).numpy())
    return predictions


def predict_supervised(run_dir, columns, device='cpu'):
    return np.mean(predict_supervised_members(run_dir, columns, device), axis=0)


def _raw_features(cfg):
    deps = derived_dependencies(cfg['derived'])
    raw = set(cfg['features']) - deps.keys()
    for names in deps.values(): raw.update(names)
    return sorted(raw)


def infer_supervised(run_dir, files, output, device='cpu'):
    from .saveroot import save_extra_branches_root
    manifest = json.loads((Path(run_dir)/'manifest.json').read_text())
    cfg = manifest['config']
    names = _raw_features(cfg)
    counts, parts = [], []
    for path in files:
        with uproot.open(path) as root:
            tree = root[cfg['tree_name']]
            counts.append(tree.num_entries)
            parts.append({name: tree[name].array(library='np') for name in names})
    cols = {k: np.concatenate([part[k] for part in parts]) for k in names}
    score = predict_supervised(run_dir, cols, device)[:, cfg['pos_class']]
    selected = score >= manifest['working_point']['threshold']
    return save_extra_branches_root(str(output), cfg['tree_name'], files, counts,
        {'supervised_score': score, 'supervised_selected': selected.astype('i4')}, 'ALL', [], False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Replay a supervised classifier on unlabeled ROOT files')
    parser.add_argument('--run_dir', required=True)
    parser.add_argument('--files', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    print(infer_supervised(**vars(parser.parse_args())))
