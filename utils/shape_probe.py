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


def _auc(models, x, y, w):
    if not models or not y.any() or y.all():
        return None
    scores = np.mean([model.predict_proba(x)[:,1] for model in models],axis=0)
    return float(roc_auc_score(y,scores,sample_weight=w))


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
                    auc = _auc([model],x[test],y[test],w[test])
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
        rows.append(dict(selection=name,category=category,events=len(np.unique(groups[keep])),
                         passed=int(y.sum()),failed=int((~y).sum()),reason=reason,
                         auc=None if reason else _auc(models,x[keep],y,w[keep])))
    return rows
