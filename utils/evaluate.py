"""Compare external ROOT scores and an ordered cut flow on the same rows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import uproot

from .event_weights import _vector, constant_per_event, group_ids, max_per_event
from .expressions import evaluate_expression, evaluate_selection, extract_expression_variables, selection_variables
from .weighted import compare_selections, evaluate_weights, joint_efficiency
from .working_points import physics_metrics, scan_working_points


def _rule(value):
    return {'expr': value} if isinstance(value, str) else value


def _sources(axis):
    return {axis['column']} if 'column' in axis else extract_expression_variables(axis['expr'])


def _axes(cfg, dev):
    if not dev:
        return cfg['observables']
    return cfg['shape_probe']['axes'] if cfg['shape_probe'] else ()


def _cut_rules(cfg, dev):
    if not dev:
        return cfg['cuts']
    requested = cfg['shape_probe']['selections'] if cfg['shape_probe'] else ()
    names = list(cfg['cuts'])
    end = max((i+1 for i,k in enumerate(names) if k in requested), default=0)
    return {k:cfg['cuts'][k] for k in names[:end]}


def _config(config):
    defaults = dict(tree_name='Events', pos_class=1, cuts={}, models={}, weights={'nominal':'1'},
                    regions={}, strata=[], group_by=[], evaluation_unit='candidate',
                    development=[], bootstrap_reps=0, seed=0, expected_yields=None, observables={},
                    joint_observables={}, shape_probe=None)
    required = {'samples','target','run_dir'}
    if not isinstance(config, dict) or required-config.keys() or config.keys()-defaults.keys()-required:
        raise ValueError('unknown or missing evaluation keys')
    cfg = {**defaults, **config}
    json.dumps(cfg, allow_nan=False)
    for key in ('tree_name','target','run_dir'):
        if not isinstance(cfg[key],str) or not cfg[key].strip():
            raise ValueError(f'invalid {key}')
    for key in ('group_by','strata'):
        names = cfg[key]
        if (not isinstance(names,list) or any(not isinstance(n,str) or not n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError(f'invalid {key}')
    for key in ('samples','weights','models','regions','cuts','observables','joint_observables'):
        if not isinstance(cfg[key],dict) or any(not isinstance(k,str) or not k.strip() for k in cfg[key]):
            raise ValueError(f'expected named {key}')
    if not cfg['samples'] or not (cfg['cuts'] or cfg['models']) or 'nominal' not in cfg['weights']:
        raise ValueError('need samples, a cut or model, and nominal weights')
    if not isinstance(cfg['development'],list) or (cfg['development'] and not cfg['models'] and not cfg['shape_probe']):
        raise ValueError('development requires models or shape_probe and a file list')
    if cfg['evaluation_unit'] not in ('event','candidate') or (not cfg['group_by'] and
            (cfg['development'] or cfg['evaluation_unit']=='event')):
        raise ValueError('development scans and event evaluation require group_by')
    if type(cfg['pos_class']) is not int or any(type(cfg[k]) is not int or cfg[k]<0 for k in ('seed','bootstrap_reps')):
        raise ValueError('invalid pos_class, bootstrap_reps or seed')
    names = ['preselection', *cfg['cuts'], *cfg['models']]
    if len(set(names)) != len(names) or 'all' in cfg['regions'] or 'development' in cfg['samples']:
        raise ValueError('duplicate or reserved evaluation name')
    for item in cfg['observables'].values():
        if (not isinstance(item,dict) or set(item) not in ({'column','bins'},{'expr','bins'}) or
                not isinstance(item.get('column',item.get('expr')),str) or not _sources(item)):
            raise ValueError('observables require a column or expression and bins')
    for axes in cfg['joint_observables'].values():
        if (not isinstance(axes,list) or len(axes)<2 or
                any(not isinstance(k,str) or k not in cfg['observables'] for k in axes) or
                len(set(axes))!=len(axes)):
            raise ValueError('joint_observables requires distinct configured observable names')
    for model in cfg['models'].values():
        if not isinstance(model,dict) or set(model) != {'score','working_point'}:
            raise ValueError('models require score and working_point')
        spec = model['working_point']
        if not isinstance(spec,dict) or not isinstance(spec.get('objective'),str):
            raise ValueError('missing working point objective')
        if not cfg['development'] and spec['objective'] != 'fixed':
            raise ValueError('optimized working points require development data')
        if cfg['target'] in extract_expression_variables(model['score']):
            raise ValueError('score cannot depend on the target label')
    for rule in cfg['cuts'].values():
        if cfg['target'] in selection_variables(_rule(rule)):
            raise ValueError('cuts cannot depend on the target label')
    probe = cfg['shape_probe']
    if probe is not None:
        options = {'bootstrap_reps','permutation_reps'}
        if (not cfg['development'] or not isinstance(probe,dict) or set(probe)-options!={'axes','selections','folds'}
                or type(probe['folds']) is not int or probe['folds']<2):
            raise ValueError('shape_probe needs development, axes, selections and at least two folds')
        for key in options:
            count = probe.get(key,0)
            if type(count) is not int or count < 0:
                raise ValueError(f'invalid shape_probe {key}')
        for key,choices in [('axes',cfg['observables']),('selections',names[1:])]:
            items = probe[key]
            if (not isinstance(items,list) or not items or any(not isinstance(k,str) or k not in choices for k in items)
                    or len(set(items))!=len(items)):
                raise ValueError(f'invalid shape_probe {key}')
        blocked = {cfg['target'],*cfg['group_by']}
        for name in probe['selections']:
            if name in cfg['models']:
                blocked.update(extract_expression_variables(cfg['models'][name]['score']))
        if any(_sources(cfg['observables'][key]) & blocked for key in probe['axes']):
            raise ValueError('probe axes cannot use target, group keys or selected score inputs')
    return cfg


def _read(cfg, name, files, report, seen):
    if not isinstance(files,list) or not files or any(not isinstance(f,str) for f in files):
        raise ValueError(f'{name}: expected nonempty ROOT file list')
    dev = name == 'development'
    expressions = {'nominal':cfg['weights']['nominal']} if dev else cfg['weights']
    fields = {cfg['target'], *cfg['group_by']}
    for expr in [*expressions.values(), *(m['score'] for m in cfg['models'].values())]:
        fields.update(extract_expression_variables(expr))
    for key in _axes(cfg,dev):
        fields.update(_sources(cfg['observables'][key]))
    for rule in _cut_rules(cfg,dev).values():
        fields.update(selection_variables(_rule(rule)))
    if not dev:
        fields.update(cfg['strata'])
        for rule in cfg['regions'].values():
            fields.update(selection_variables(_rule(rule)))
    parts = {key:[] for key in fields}
    for filename in files:
        path = Path(filename).resolve(strict=True)
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in seen:
            raise ValueError(f'duplicate ROOT input: {path}')
        seen.add(identity)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if digest in seen:
            raise ValueError(f'duplicate ROOT content: {path}')
        seen.add(digest)
        with uproot.open(path) as root:
            tree = root[cfg['tree_name']]
            for key in fields:
                if key not in tree:
                    raise ValueError(f'{path}: missing column {key}')
                array = tree[key].array(library='np')
                if array.ndim != 1 or array.dtype.kind not in 'iufb':
                    raise ValueError(f'{key}: expected a scalar numeric branch')
                parts[key].append(array)
        if path.stat().st_ctime_ns != stat.st_ctime_ns:
            raise ValueError(f'input changed while reading {path}')
        report['inputs'].append(dict(sample=name, path=str(path), sha256=digest))
    cols = {k:np.concatenate(v) for k,v in parts.items()}
    for key in [cfg['target'],*cfg['group_by'],*([] if dev else cfg['strata'])]:
        if cols[key].dtype.kind not in 'iub':
            raise ValueError(f'{key}: labels and keys must be integers without lossy promotion')
    if not len(cols[cfg['target']]):
        raise ValueError(f'{name}: empty ROOT sample')
    return cols


def _view(cfg, cols, mask, dev=False):
    ids = group_ids(cfg, cols, mask)
    labels = cols[cfg['target']][mask]
    weights = {k:_vector(expr,cols,mask) for k,expr in cfg['weights'].items() if not dev or k=='nominal'}
    scores = {k:_vector(m['score'],cols,mask) for k,m in cfg['models'].items()}
    cuts = {}
    observables = {}
    for name in _axes(cfg,dev):
        item = cfg['observables'][name]
        values = cols[item['column']] if 'column' in item else evaluate_expression(item['expr'],cols,float_arithmetic=True)
        observables[name] = values[mask]
    passed = np.ones(len(ids),bool)
    for name,rule in _cut_rules(cfg,dev).items():
        passed = passed & evaluate_selection(_rule(rule),cols)[mask]
        cuts[name] = passed
    if cfg['evaluation_unit']=='event':
        labels = constant_per_event(labels,ids)
        weights = {k:constant_per_event(w,ids) for k,w in weights.items()}
        scores = {k:max_per_event(ids,s) for k,s in scores.items()}
        observables = {k:constant_per_event(v,ids) for k,v in observables.items()}
        # Require one candidate to pass every preceding cut before reducing to events.
        cuts = {k:np.bincount(ids,weights=v)>0 for k,v in cuts.items()}
        ids = np.arange(len(labels))
    return labels==cfg['pos_class'], ids, weights, scores, cuts, observables


def _scopes(cfg, cols):
    all_rows = np.ones(len(cols[cfg['target']]),bool)
    yield 'all', all_rows
    for name,spec in cfg['regions'].items():
        yield name, evaluate_selection(_rule(spec),cols)
    if cfg['strata']:
        keys = np.rec.fromarrays([cols[k] for k in cfg['strata']])
        for key in np.unique(keys):
            name = ', '.join(f'{k}={v}' for k,v in zip(cfg['strata'],key.tolist()))
            if name in cfg['regions']:
                raise ValueError(f'region and stratum names collide: {name}')
            yield name, keys==key


def _decisions(points, scores, cuts):
    return {**cuts, **{k:s>=points[k]['threshold'] for k,s in scores.items()}}


def _record(report, sample, region, view, signed, probes):
    cfg, points = report['config'], report['working_points']
    signal, groups, weights, scores, cuts, observables = view
    every = np.ones(len(signal),bool)
    baseline = next(reversed(cuts.values()),every)
    selected = {'preselection':every, **_decisions(points,scores,cuts)}
    if probes and region=='all':
        from .shape_probe import score_probes
        report['shape_probe']['samples'][sample] = score_probes(cfg,view,selected,probes)
    expected = cfg['expected_yields'] if region=='all' else None
    previous = {}
    for name,mask in selected.items():
        kind = 'model' if name in scores else 'cut' if name in cuts else 'preselection'
        stats = evaluate_weights(signal,scores.get(name,every),mask,weights,groups,
                                 seed=cfg['seed'],bootstrap_reps=cfg['bootstrap_reps'],
                                 expected_yields=expected, signed_names=signed,
                                 baseline=baseline if kind=='model' else None)
        for variant,d in stats.items():
            if kind!='model':
                d.update(roc=None,auc=None,histogram=[])
            if observables:
                d['distributions'] = {}
                for key,values in observables.items():
                    bins = cfg['observables'][key]['bins']
                    d['distributions'][key] = {category:compare_selections(
                        values,bins,scope,scope & mask,weights=weights[variant],event_keys=groups,
                        signed=d['signed']) for category,scope in [('signal',signal),('background',~signal)]}
            if cfg['joint_observables']:
                d['joint'] = {name: {category:joint_efficiency(
                    axes,observables,cfg['observables'],scope,mask,weights[variant],groups,d['signed'])
                    for category,scope in [('signal',signal),('background',~signal)]}
                    for name,axes in cfg['joint_observables'].items()}
            row = dict(sample=sample,region=region,weight=variant,selection=name,kind=kind,
                       threshold=points[name]['threshold'] if kind=='model' else None)
            row.update({k:d[k] for k in ('signed','signal_efficiency','background_efficiency','purity','auc')})
            for category,counts in d['yields'].items():
                before, after = counts['before'],counts['after']
                row[category+'_before'] = before['sumw']
                row[category+'_after'] = after['sumw']
                row[category+'_count'] = after['entries']
                row[category+'_sumw2'] = after['sumw2']
                key = variant,category
                denominator = previous.get(key)
                row[category+'_step_efficiency'] = (after['sumw']/denominator
                    if kind=='cut' and denominator and not d['signed'] else None)
                previous[key] = after['sumw']
                if kind=='model':
                    row['delta_'+category] = d['delta'][category]['sumw']
                    row['delta_'+category+'_variance'] = d['delta'][category]['sumw2']
            se,be = d['signal_efficiency'],d['background_efficiency']
            row['background_rejection'] = 1-be if be is not None else None
            if expected is not None and se is not None and be is not None:
                row.update(physics_metrics(se,be,expected,**report['metric_parameters']))
            report['rows'].append(row)
            report['details'].append(d)


def run_evaluation(config):
    """Lock cuts before reading any evaluation sample and write a new report."""
    from .evaluation_report import write_report
    cfg = _config(config)
    out = Path(cfg['run_dir'])
    if out.exists():
        raise FileExistsError(out)
    seen, development = set(), set()
    report = dict(config=cfg,inputs=[],working_points={},rows=[],details=[],empty_regions=[],
                  baseline=next(reversed(cfg['cuts']),'preselection'),metric_parameters={})
    for key in ('a','background_relative_uncertainty'):
        for model in cfg['models'].values():
            spec = model['working_point']
            if key in spec and report['metric_parameters'].setdefault(key,spec[key]) != spec[key]:
                raise ValueError(f'use the same {key} for all model comparisons')
    if cfg['expected_yields'] is not None:
        physics_metrics(1.,1.,cfg['expected_yields'],**report['metric_parameters'])
    if cfg['development']:
        cols = _read(cfg,'development',cfg['development'],report,seen)
        development.update(zip(*(cols[k].tolist() for k in cfg['group_by'])))
        view = _view(cfg,cols,np.ones(len(cols[cfg['target']]),bool),dev=True)
        signal,groups,weights,scores,cuts,_ = view
    for name, model in cfg['models'].items():
        spec = model['working_point']
        if cfg['development']:
            point = scan_working_points(signal,scores[name],weights['nominal'],spec,
                                        expected_yields=cfg['expected_yields'],
                                        groups=groups if cfg['evaluation_unit']=='candidate' else None)
        else:
            if set(spec)!={'objective','threshold'} or type(spec['threshold']) not in (float,int):
                raise ValueError('fixed working point requires a numeric threshold')
            point = dict(**spec,scan=dict(threshold=[],signal_efficiency=[],background_efficiency=[],value=[],background_neff=[]))
        report['working_points'][name] = point
    probes = None
    if cfg['shape_probe']:
        from .shape_probe import fit_probes
        probes,summary = fit_probes(cfg,view,_decisions(report['working_points'],scores,cuts))
        report['shape_probe'] = dict(development=summary,samples={})
    for sample,files in cfg['samples'].items():
        cols = _read(cfg,sample,files,report,seen)
        if development and not development.isdisjoint(zip(*(cols[k].tolist() for k in cfg['group_by']))):
            raise ValueError(f'{sample}: event overlap with development')
        for region,mask in _scopes(cfg,cols):
            if not mask.any():
                report['empty_regions'].append(dict(sample=sample,region=region))
                continue
            view = _view(cfg,cols,mask)
            if region=='all':
                signed = {k for k,w in view[2].items() if np.any(w<0)}
            _record(report,sample,region,view,signed,probes)
    out.mkdir(parents=True,exist_ok=False)
    write_report(out, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    result = run_evaluation(json.loads(parser.parse_args().config.read_text()))
    print('Locked thresholds:', {k:v['threshold'] for k,v in result['working_points'].items()})
    print('Report:', result['config']['run_dir'])
