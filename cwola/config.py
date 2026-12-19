"""Strict configuration boundary for the standalone CWoLa runner."""
from copy import deepcopy
import json
import re
from utils.expressions import selection_variables, validate_branch_roles
from utils.preprocessing import derived_dependencies


def validate_cwola_config(config):
    if not isinstance(config, dict) or set(config) - {'controls', 'diagnostics','decorrelation','calibration'} != {'data', 'variables', 'selection', 'split', 'model', 'training', 'output'}:
        raise ValueError('config requires data, variables, selection, split, model, training and output only')
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('expected finite JSON values') from exc
    cfg = deepcopy(config)
    def section(name, allowed, required):
        value = cfg[name]
        if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
            raise ValueError(f'invalid {name} keys')
        return value
    def names(value, name, nonempty=False):
        if not isinstance(value, list) or (nonempty and not value) or any(not isinstance(x, str) or not x for x in value) or len(value) != len(set(value)):
            raise ValueError(f'{name} must be a list of distinct nonempty strings')
        return value
    data = section('data', ('train_files','tree_name','eval_sets','keep_branches','extra_trees','per_file'), ('train_files','tree_name'))
    names(data['train_files'], 'train_files', True)
    if not isinstance(data['tree_name'], str) or not data['tree_name']: raise ValueError('tree_name must be nonempty')
    data.setdefault('eval_sets', {}); data.setdefault('keep_branches', 'ALL'); data.setdefault('extra_trees', []); data.setdefault('per_file', False)
    if not isinstance(data['eval_sets'], dict) or any(not isinstance(k, str) or not k or '/' in k or k in ('.','..') for k in data['eval_sets']): raise ValueError('invalid eval_sets')
    for files in data['eval_sets'].values(): names(files, 'eval set files', True)
    if not isinstance(data['keep_branches'], (str, list)): raise ValueError('invalid keep_branches')
    if isinstance(data['keep_branches'], list): names(data['keep_branches'], 'keep_branches')
    names(data['extra_trees'], 'extra_trees')
    if type(data['per_file']) is not bool: raise ValueError('per_file must be boolean')
    variables = section('variables', ('features','label_branches','protected_branches','observer_branches'), ('features','label_branches'))
    variables.setdefault('protected_branches', []); variables.setdefault('observer_branches', [])
    for key in ('label_branches','protected_branches','observer_branches'): names(variables[key], key)
    features = variables['features']
    if not isinstance(features, dict) or set(features) - {'scalar_branches','array_spec','pad_value','derived','drop_features','append_valid_mask','missing_sentinels','impute'} or 'scalar_branches' not in features: raise ValueError('invalid features')
    names(features['scalar_branches'], 'scalar_branches')
    features.setdefault('array_spec', []); features.setdefault('pad_value', 0.0)
    specs = features['array_spec']
    if not isinstance(specs, list) or any(not isinstance(x, list) or len(x) != 2 or not isinstance(x[0], str) or not x[0] or type(x[1]) is not int or x[1] < 1 for x in specs): raise ValueError('array_spec must be [name, positive length] pairs')
    feature_names = features['scalar_branches'] + [x[0] for x in specs]
    deps = derived_dependencies(features.get('derived', []))
    names(feature_names + list(deps), 'feature branches', True)
    drop = names(features.get('drop_features', []), 'drop_features')
    if not set(drop) < set(feature_names + list(deps)):
        raise ValueError('drop_features must leave an input and contain only configured names')
    feature_names += list(deps) + list(set().union(*deps.values()))
    if features.get('impute', 'median') not in ('mean', 'median') or type(features.get('append_valid_mask', False)) is not bool:
        raise ValueError('invalid preprocessing')
    sentinels = features.get('missing_sentinels', [])
    if not isinstance(sentinels, list) or any(type(x) not in (int, float) for x in sentinels):
        raise ValueError('invalid missing_sentinels')
    if type(features['pad_value']) not in (int, float): raise ValueError('pad_value must be numeric')
    decor = cfg.setdefault('decorrelation', {})
    section('decorrelation', {'disco', 'reweight'}, ())
    defaults = {'disco': {'lambda': 0., 'subset': 'mixture_0', 'max_samples': 512},
                'reweight': {'mode': 'match_mixture_0', 'bins': 10, 'max_weight': 10.},
                'calibration': {'reference_mixture': 0, 'bins': 10, 'min_bin_count': 20}}
    original = variables['protected_branches'][:]
    for key, options in defaults.items():
        spec = (cfg if key == 'calibration' else decor).setdefault(key, {})
        if not isinstance(spec, dict) or set(spec) - {'enabled', 'protected_branches'} - options.keys():
            raise ValueError(f'invalid {key} options')
        if type(spec.setdefault('enabled', False)) is not bool:
            raise ValueError(f'invalid {key}.enabled')
        for option, default in options.items(): spec.setdefault(option, default)
        if spec.setdefault('protected_branches', None) is None and spec['enabled']:
            spec['protected_branches'] = original[:]
        if spec['protected_branches'] is not None:
            names(spec['protected_branches'], f'{key}.protected_branches', spec['enabled'])
        if spec['enabled']:
            for branch in spec['protected_branches']:
                if branch not in variables['protected_branches']: variables['protected_branches'].append(branch)
        for option in ('bins', 'max_samples', 'min_bin_count'):
            if option in spec and (type(spec[option]) is not int or spec[option] < (4 if option == 'max_samples' else 1)):
                raise ValueError(f'invalid {key}.{option}')
    disco, rw, cal = decor['disco'], decor['reweight'], cfg['calibration']
    if disco['subset'] not in ('mixture_0', 'all', 'per_mixture') or type(disco['lambda']) not in (float,int) or disco['lambda'] < 0 or (disco['enabled'] and not disco['lambda']):
        raise ValueError('invalid disco subset or lambda')
    if rw['mode'] not in ('match_mixture_0', 'uniform_within_mixture') or type(rw['max_weight']) not in (float,int) or rw['max_weight'] < 1:
        raise ValueError('invalid reweight mode or max_weight')
    if type(cal['reference_mixture']) is not int or cal['reference_mixture'] not in (0, 1):
        raise ValueError('invalid reference_mixture')
    validate_branch_roles(feature_names, variables['label_branches'], variables['protected_branches'], variables['observer_branches'])
    selection = section('selection', ('mixture_1','mixture_0'), ('mixture_1','mixture_0'))
    selection_names = selection_variables(selection['mixture_1']) | selection_variables(selection['mixture_0'])
    if set(feature_names) & selection_names: raise ValueError('features overlap selection variables')
    split = section('split', ('group_branches','n_folds','seed'), ('group_branches','n_folds','seed'))
    names(split['group_branches'], 'group_branches', True)
    if type(split['n_folds']) is not int or split['n_folds'] < 2 or type(split['seed']) is not int: raise ValueError('invalid split parameters')
    model = section('model', ('model_class','model_args'), ('model_class',))
    model.setdefault('model_args', {})
    if not isinstance(model['model_class'], str) or '.' not in model['model_class'] or not isinstance(model['model_args'], dict): raise ValueError('invalid model')
    if not re.fullmatch(r'model(?:\.[A-Za-z]\w*){2,}', model['model_class']):
        raise ValueError('expected a project model class')
    if set(model['model_args']) & {'in_dim', 'task', 'num_classes'}:
        raise ValueError('model dimensions and task are derived')
    training = section('training', ('epochs','batch_size','lr','weight_decay','sampling','device','seed','early_stop_patience','ensemble_mode'), ('epochs','batch_size','lr','device','seed'))
    for key, default in [('weight_decay', 0.0),('sampling','balanced'),('early_stop_patience',0),('ensemble_mode','mean_score')]: training.setdefault(key, default)
    for key in ('epochs','batch_size','seed','early_stop_patience'):
        if type(training[key]) is not int: raise ValueError(f'{key} must be an integer')
    if training['epochs'] < 1 or training['batch_size'] < 2 or training['early_stop_patience'] < 0: raise ValueError('invalid training sizes')
    if any(type(training[k]) not in (int,float) for k in ('lr','weight_decay')) or not 0 < training['lr'] or training['weight_decay'] < 0: raise ValueError('invalid optimizer parameters')
    if training['sampling'] not in ('balanced','stratified') or training['ensemble_mode'] not in ('mean_score','mean_logit') or not isinstance(training['device'], str): raise ValueError('invalid training options')
    if training['sampling'] == 'balanced' and training['batch_size'] % 2:
        raise ValueError('balanced batch size must be even')
    if not re.fullmatch(r'(cpu|cuda|mps)(:[0-9]+)?', training['device']):
        raise ValueError('invalid device')
    if not all(0 <= seed < 2**32 for seed in (training['seed'], split['seed'])):
        raise ValueError('invalid seed')
    output = section('output', ('run_dir','output_root'), ('run_dir','output_root'))
    if any(not isinstance(output[k], str) or not output[k] for k in ('run_dir','output_root')): raise ValueError('invalid output paths')
    controls = cfg.setdefault('controls', {})
    section('controls', {'shuffle_mixture_labels', 'ablation_groups'}, ())
    if type(controls.setdefault('shuffle_mixture_labels', False)) is not bool:
        raise ValueError('invalid shuffle_mixture_labels')
    groups = controls.get('ablation_groups', {})
    if not isinstance(groups, dict): raise ValueError('invalid ablation_groups')
    for group in groups.values(): names(group, 'ablation group', True)
    diag = cfg.setdefault('diagnostics', {})
    section('diagnostics', {'enabled','thresholds','retention_quantiles','bins','regions','corr_warn_threshold','dcor_warn_threshold','reference_region'}, ())
    if type(diag.setdefault('enabled', True)) is not bool or type(diag.setdefault('bins', 20)) is not int or diag['bins'] < 2:
        raise ValueError('invalid diagnostics settings')
    diag.setdefault('thresholds', [])
    diag.setdefault('retention_quantiles', [] if diag['thresholds'] else [.5,.2,.1,.05])
    for key in ('thresholds','retention_quantiles'):
        if not isinstance(diag[key], list) or any(type(q) not in (int,float) or not 0 <= q <= 1 for q in diag[key]):
            raise ValueError('invalid score thresholds')
    for key, default in [('corr_warn_threshold', .2), ('dcor_warn_threshold', .15)]:
        if type(diag.setdefault(key, default)) not in (int,float) or not 0 <= diag[key] <= 1:
            raise ValueError('invalid warning threshold')
    if not isinstance(diag.setdefault('regions', {}), dict): raise ValueError('invalid regions')
    for spec in diag['regions'].values(): selection_variables(spec)
    if 'reference_region' in diag and diag['reference_region'] not in diag['regions']:
        raise ValueError('unknown reference_region')
    return cfg
