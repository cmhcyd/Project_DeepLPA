"""Group-disjoint CWoLa cross-fitting and standalone ensemble inference."""
import importlib
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from strategy import build_strategy
from utils.dataset import normalize_features
from utils.decorrelation import disco_loss, compute_protected_bin_weights, ConditionalQuantileCalibrator
from utils.group_split import split_event_group_kfold
from utils.saveroot import save_extra_branches_root
from .config import validate_cwola_config
from .data import BalancedMixtureBatchSampler, load_data, shuffle_group_labels
from utils.preprocessing import fit_masked_scaler, apply_masked_scaler

_DISCLAIMER = 'cwola_score is a mixture discriminant and must not be interpreted as a physical signal probability'


def _model(cfg, dimensions):
    module, name = cfg['model']['model_class'].rsplit('.', 1)
    cls = getattr(importlib.import_module(module), name)
    if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
        raise ValueError('expected a torch module class')
    return cls(in_dim=dimensions, num_classes=2, task='classification', **cfg['model']['model_args'])


def _logits(model, x, device, batch_size):
    model.eval()
    output = []
    with torch.no_grad():
        for begin in range(0, len(x), batch_size):
            value = model(torch.from_numpy(x[begin:begin+batch_size]).to(device))
            if value.shape != (len(x[begin:begin+batch_size]), 2): raise ValueError('model must output two logits')
            output.append(value.cpu().numpy())
    return np.concatenate(output) if output else np.empty((0, 2), dtype=np.float32)


def _score(logits):
    return torch.softmax(torch.as_tensor(logits), dim=1)[:, 1].numpy()


def _ensemble(model_logits, mode):
    return _score(np.mean(model_logits, axis=0)) if mode == 'mean_logit' else np.mean([_score(item) for item in model_logits], axis=0)


def _summary(mixture, score):
    active = mixture >= 0
    auc = float(roc_auc_score(mixture[active], score[active])) if len(np.unique(mixture[active])) == 2 else None
    return {'rows': len(mixture), 'mixture_0': int((mixture == 0).sum()), 'mixture_1': int((mixture == 1).sum()), 'mixture_auc': auc}


def _write(cfg, files, counts, output, score, folds, mixture, calibrated=None):
    extra = {'cwola_score': score.astype('f4'), 'cwola_fold': folds.astype('i4'), 'mixture_id': mixture.astype('i4')}
    if calibrated is not None:
        extra['cwola_score_cal'] = calibrated.astype('f4')
    return save_extra_branches_root(output, cfg['data']['tree_name'], files, counts, extra, cfg['data']['keep_branches'],
                                    cfg['data']['extra_trees'], cfg['data']['per_file'])


def _protected(observed, spec, cfg):
    missing = set(spec['protected_branches']) - observed.keys()
    if missing:
        raise ValueError(f'missing protected branches: {sorted(missing)}')
    matrix = np.column_stack([np.asarray(observed[k], dtype=float) for k in spec['protected_branches']])
    matrix[np.isin(matrix, cfg['variables']['features'].get('missing_sentinels', []))] = np.nan
    return matrix


def _penalty(logits, labels, protected, spec, generator):
    score = logits.softmax(1)[:, 1]
    classes = {'all': [None], 'mixture_0': [0], 'per_mixture': [0, 1]}
    terms = []
    for cls in classes[spec['subset']]:
        select = slice(None) if cls is None else labels == cls
        terms.append(disco_loss(score[select], protected[select], max_samples=spec['max_samples'], generator=generator))
    return torch.stack(terms).mean()


def _normalize(x, mask, scaler):
    if 'fill_values' in scaler or 'fill' in scaler:
        return apply_masked_scaler(x, mask, scaler)
    return normalize_features(x, scaler)


def _array_digest(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256(f'{array.dtype.str}:{array.shape}:'.encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _file_identities(files):
    identities = []
    for name in files:
        path = Path(name).resolve()
        with path.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        identities.append({'path': str(path), 'sha256': digest})
    return identities


def _training_data(cfg, expected=None):
    files = cfg['data']['train_files']
    identities = _file_identities(files)
    if expected is not None and identities != expected.get('files'):
        raise ValueError('training input fingerprint mismatch: file order, path or content changed')
    variables = cfg['variables']
    groups = cfg['split']['group_branches']
    read_vars = dict(variables, observer_branches=variables['observer_branches'] + groups)
    metadata = {}
    x, mask, mixture, counts, names = load_data(files, dict(cfg, variables=read_vars), metadata=metadata)
    observed = metadata['observations']
    if cfg['controls']['shuffle_mixture_labels']:
        mixture = shuffle_group_labels(mixture, [observed[k] for k in groups], cfg['training']['seed'])
    fingerprint = {'files': identities, 'features': _array_digest(x), 'valid_mask': _array_digest(mask),
                   'mixture_id': _array_digest(mixture),
                   'event_keys': [[k, _array_digest(observed[k])] for k in groups],
                   'protected': {k: _array_digest(observed[k]) for k in variables['protected_branches']}}
    if expected is not None and fingerprint != expected:
        raise ValueError('training input fingerprint mismatch: ordered rows or variables changed')
    return x, mask, mixture, counts, names, observed, fingerprint


def train_cwola(config):
    cfg = validate_cwola_config(config)
    run = Path(cfg['output']['run_dir'])
    if run.exists(): raise FileExistsError(f'run directory already exists: {run}')
    files = cfg['data']['train_files']
    x, valid_mask, mixture, counts, names, observed, fingerprint = _training_data(cfg)
    disco, rw, cal = cfg['decorrelation']['disco'], cfg['decorrelation']['reweight'], cfg['calibration']
    calibrated = None
    if cal['enabled']:
        cal_x = _protected(observed, cal, cfg)
        calibrated = np.empty(len(x), dtype='f4')
        inactive_cal = []
    features = cfg['variables']['features']
    append = features.get('append_valid_mask', False)
    masked = append or features.get('derived') or features.get('missing_sentinels') or 'impute' in features or not np.isfinite(x).all()
    active = mixture >= 0
    folds = split_event_group_kfold(files, cfg['data']['tree_name'], cfg['split']['group_branches'], cfg['split']['n_folds'],
                                   cfg['split']['seed'], len(x), mixture, active)
    run.mkdir(parents=True, exist_ok=False)
    np.savez(run/'splits.npz', file_event_counts=np.asarray(counts, dtype=np.int64), mixture_id=mixture, cwola_fold=folds)
    manifest = {'config': cfg, 'seed': cfg['training']['seed'], 'feature_names': names, 'score_disclaimer': _DISCLAIMER}
    manifest['input_fingerprint'] = fingerprint
    if cal['enabled']:
        manifest['calibration_disclaimer'] = 'cwola_score_cal is a conditional rank, not a physical signal probability'
    manifest['fold_sha256'] = _array_digest(folds)
    manifest['model_inputs'] = names + ([f'{n}_valid' for n in names] if append else [])
    (run/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    device = torch.device(cfg['training']['device']); options = cfg['training']
    scores = np.empty(len(x), dtype=np.float32); unassigned_logits = []
    for fold in range(cfg['split']['n_folds']):
        torch.manual_seed(options['seed'] + fold)
        train_idx = np.flatnonzero(active & (folds != fold)); val_idx = np.flatnonzero(folds == fold)
        if masked:
            scaler = fit_masked_scaler(x[train_idx], valid_mask[train_idx], features.get('impute', 'median'), append)
        else:
            mean = x[train_idx].mean(axis=0, keepdims=True)
            std = x[train_idx].std(axis=0, keepdims=True)
            std[std == 0] = 1.0
            scaler = {'mean': mean, 'std': std}
        normalized = _normalize(x, valid_mask, scaler)
        model = _model(cfg, normalized.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'], weight_decay=options['weight_decay'])
        weights = None
        train_y = mixture[train_idx]
        if rw['enabled']:
            weights, weight_info = compute_protected_bin_weights(_protected(observed, rw, cfg)[train_idx], train_y,
                bins=rw['bins'], mode=rw['mode'], max_weight=rw['max_weight'])
        sampler = BalancedMixtureBatchSampler(train_y, options['batch_size'], options['sampling'], options['seed'] + fold, sample_weights=weights)
        tensors = [torch.from_numpy(normalized[train_idx]), torch.from_numpy(train_y).long()]
        if disco['enabled']:
            values = _protected(observed, disco, cfg)[train_idx]
            values[~np.isfinite(values)] = np.nan
            if not np.isfinite(values).all(1).any(): raise ValueError('no valid DisCo training rows')
            center, scale = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
            scale[scale == 0] = 1.
            tensors.append(torch.from_numpy(((values-center)/scale).astype('f4')))
            generator = torch.Generator().manual_seed(options['seed'] + fold)
        dataset = TensorDataset(*tensors)
        loader = DataLoader(dataset, batch_sampler=sampler)
        strategy = build_strategy({'strategy':'cwola'})
        folder = run / f'fold_{fold}'; folder.mkdir()
        if rw['enabled']:
            (folder/'reweight.json').write_text(json.dumps(weight_info))
        if disco['enabled']:
            np.savez(folder/'disco.npz', mean=center, std=scale)
        np.savez(folder/'scaler.npz', **scaler)
        history = []; best = float('inf'); stale = 0
        for epoch in range(options['epochs']):
            model.train(); losses = []
            for batch_x, labels, *aux in loader:
                optimizer.zero_grad()
                batch = {'features':batch_x.to(device), 'mixture':labels.to(device)}
                if disco['enabled']:
                    # Reuse the same dropout realization and batch statistics for both objectives.
                    logits = model(batch['features'])
                    loss = strategy.compute_loss(lambda _: logits, batch)
                    loss = loss + disco['lambda'] * _penalty(logits, batch['mixture'], aux[0].to(device), disco, generator)
                else:
                    loss = strategy.compute_loss(model, batch)
                loss.backward(); optimizer.step(); losses.append(float(loss.item()))
            logits = _logits(model, normalized[val_idx], device, options['batch_size'])
            validation = float(torch.nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(mixture[val_idx]).long()).item())
            history.append({'epoch': epoch+1, 'train_loss': float(np.mean(losses)), 'val_loss': validation})
            # Held-out labels are diagnostics only, never a checkpoint selector.
            monitor = history[-1]['train_loss']
            if not np.isfinite([validation, monitor]).all():
                raise ValueError('non-finite loss')
            if not options['early_stop_patience'] or monitor < best:
                best = monitor; stale = 0; torch.save(model.state_dict(), folder/'model.pt')
            else:
                stale += 1
                if options['early_stop_patience'] and stale >= options['early_stop_patience']: break
        (folder/'history.json').write_text(json.dumps(history, indent=2), encoding='utf8')
        model.load_state_dict(torch.load(folder/'model.pt', map_location=device, weights_only=True))
        scores[val_idx] = _score(_logits(model, normalized[val_idx], device, options['batch_size']))
        if (~active).any(): unassigned_logits.append(_logits(model, normalized[~active], device, options['batch_size']))
        if cal['enabled']:
            ref = train_idx[train_y == cal['reference_mixture']]
            reference = _score(_logits(model, normalized[ref], device, options['batch_size']))
            mapper = ConditionalQuantileCalibrator(cal['bins'], cal['min_bin_count']).fit(reference, cal_x[ref])
            calibrated[val_idx] = mapper.transform(scores[val_idx], cal_x[val_idx])
            mapper.save(folder/'calibrator.npz')
            if (~active).any():
                inactive_cal.append(mapper.transform(_score(unassigned_logits[-1]), cal_x[~active]))
    if cal['enabled'] and inactive_cal:
        calibrated[~active] = np.mean(inactive_cal, axis=0)
    if (~active).any(): scores[~active] = _ensemble(unassigned_logits, options['ensemble_mode'])
    written = _write(cfg, files, counts, cfg['output']['output_root'], scores, folds, mixture, calibrated)
    summary = _summary(mixture, scores); summary['output'] = written
    (run/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    for name, eval_files in cfg['data']['eval_sets'].items():
        infer_cwola(str(run), eval_files, str(run/f'eval_{name}.root'), summary_path=str(run/f'eval_{name}.json'))
    if cfg['diagnostics']['enabled']:
        from .diagnostics import diagnose
        diagnose(run)
    return summary


def infer_cwola(run_dir, files, output_root, summary_path=None):
    run = Path(run_dir)
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf8'))
    cfg = validate_cwola_config(manifest['config'])
    meta = {}
    x, valid_mask, mixture, counts, names = load_data(files, cfg, selection_optional=True, metadata=meta)
    ranks = []
    if cfg['calibration']['enabled']:
        cal_x = _protected(meta['observations'], cfg['calibration'], cfg)
    if names != manifest['feature_names']: raise ValueError('feature order differs from saved manifest')
    device = torch.device(cfg['training']['device']); logits = []
    for fold in range(cfg['split']['n_folds']):
        folder = run/f'fold_{fold}'
        with np.load(folder/'scaler.npz', allow_pickle=False) as saved:
            normalized = _normalize(x, valid_mask, saved)
        model = _model(cfg, normalized.shape[1]).to(device)
        model.load_state_dict(torch.load(folder/'model.pt', map_location=device, weights_only=True))
        logits.append(_logits(model, normalized, device, cfg['training']['batch_size']))
        if cfg['calibration']['enabled']:
            mapper = ConditionalQuantileCalibrator.load(folder/'calibrator.npz')
            ranks.append(mapper.transform(_score(logits[-1]), cal_x))
    score = _ensemble(logits, cfg['training']['ensemble_mode'])
    written = _write(cfg, files, counts, output_root, score, np.full(len(x), -1, dtype=np.int32), mixture,
                     np.mean(ranks, axis=0) if ranks else None)
    summary = _summary(mixture, score); summary['output'] = written
    if summary_path:
        path = Path(summary_path)
        if path.exists(): raise FileExistsError(f'summary already exists: {path}')
        path.write_text(json.dumps(summary, indent=2), encoding='utf8')
    return summary
