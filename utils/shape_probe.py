"""Predict locked pass/fail decisions from physics coordinates, not class labels."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score


def _data(cfg, view):
    signal, groups, weights, _, _, observables = view
    x = np.column_stack([observables[k] for k in cfg['shape_probe']['axes']])
    w = weights['nominal']
    valid = np.isfinite(x).all(axis=1) & (w > 0)
    return x, groups, w, {'signal':valid & signal, 'background':valid & ~signal}


def _resample(y, scores, w, groups, spec, seed):
    """Conditional on fixed probe scores. Resample complete events, never rows."""
    result = dict(ci95_low=None,ci95_high=None,bootstrap_valid=0,permutation_p=None,permutation_reason=None)
    events, ids = np.unique(groups,return_inverse=True)
    n = len(events)
    levels, bins, counts = np.unique(scores,return_inverse=True,return_counts=True)
    bins = bins.reshape(-1)
    boot, perm = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
    values = []
    for _ in range(spec.get('bootstrap_reps',0)):
        multiplicity = np.bincount(boot.integers(n,size=n),minlength=n)
        weights = w*multiplicity[ids.reshape(-1)]
        pos = np.bincount(bins,weights*y,minlength=len(levels))
        neg = np.bincount(bins,weights*~y,minlength=len(levels))
        if pos.sum() and neg.sum():
            # Weighted pairs with half credit for tied scores.
            below = np.r_[0.,np.cumsum(neg[:-1])]
            values.append(float((pos/pos.sum()) @ ((below+.5*neg)/neg.sum())))
    result['bootstrap_valid'] = len(values)
    if len(values)>=2 and len(np.unique(groups[y]))>=2 and len(np.unique(groups[~y]))>=2:
        result['ci95_low'],result['ci95_high'] = np.quantile(values,[.025,.975]).tolist()
    reps = spec.get('permutation_reps',0)
    if reps:
        if n!=len(y) or not np.all(w==w[0]):
            result['permutation_reason'] = 'requires one observation per event and equal weights'
        else:
            # Twice the centered midrank sum is proportional to AUC - 0.5.
            ranks = (2*np.cumsum(counts)-counts-n)[bins]
            observed = abs(ranks[y].sum())
            extreme = sum(abs(ranks[perm.permutation(y)].sum())>=observed for _ in range(reps))
            result['permutation_p'] = float((1+extreme)/(1+reps))
    return result


def fit_probes(cfg, view, decisions):
    x, groups, w, classes = _data(cfg,view)
    if (w < 0).any():
        raise ValueError('shape_probe requires nonnegative nominal development weights')
    spec = cfg['shape_probe']
    n = spec['folds']
    ids, inverse = np.unique(groups,return_inverse=True)
    if len(ids) < n:
        raise ValueError('fewer development events than shape_probe folds')
    fold = np.random.default_rng(cfg['seed']).permutation(len(ids))[inverse.reshape(-1)] % n
    probes, summary = {}, []
    for name in spec['selections']:
        y = decisions[name]
        for category, keep in classes.items():
            models, folds = [], []
            for i in range(n):
                train, test = keep & (fold!=i), keep & (fold==i)
                yt = y[train]
                auc = None
                if yt.any() and not yt.all() and test.any():
                    model = ExtraTreesClassifier(n_estimators=48,random_state=i)
                    model.fit(x[train],yt,sample_weight=w[train])
                    models.append(model)
                    if y[test].any() and not y[test].all():
                        auc = float(roc_auc_score(y[test],model.predict_proba(x[test])[:,1],sample_weight=w[test]))
                folds.append(dict(fold=i,train_events=len(np.unique(groups[train])),
                                  test_events=len(np.unique(groups[test])),auc=auc))
            # Never silently average only the folds that happened to be scorable.
            aucs = [f['auc'] for f in folds]
            probes[name,category] = models if len(models)==n else []
            summary.append(dict(selection=name,category=category,folds=folds,
                                mean_fold_auc=None if None in aucs else float(np.mean(aucs))))
    return probes, summary


def score_probes(cfg, view, decisions, probes):
    x, groups, w, classes = _data(cfg,view)
    rows = []
    for (name,category), models in probes.items():
        keep = classes[category]
        y = decisions[name][keep]
        if (w < 0).any():
            reason = 'signed nominal weights'
        elif not models:
            reason = 'insufficient development support'
        elif not y.any() or y.all():
            reason = 'need both pass and fail'
        else:
            reason = None
        row = dict(selection=name,category=category,events=len(np.unique(groups[keep])),
                   passed=int(y.sum()),failed=int((~y).sum()),reason=reason,auc=None)
        if not reason:
            scores = np.mean([model.predict_proba(x[keep])[:,1] for model in models],axis=0)
            row['auc'] = float(roc_auc_score(y,scores,sample_weight=w[keep]))
            spec = cfg['shape_probe']
            if spec.get('bootstrap_reps') or spec.get('permutation_reps'):
                row.update(_resample(y,scores,w[keep],groups[keep],spec,cfg['seed']))
        rows.append(row)
    return rows
