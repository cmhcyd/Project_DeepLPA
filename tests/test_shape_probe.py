from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import uproot
from sklearn.ensemble import ExtraTreesClassifier

from utils.evaluate import _config, run_evaluation
from utils.shape_probe import _resample, fit_probes, score_probes


class ShapeProbeTest(unittest.TestCase):
    def test_cluster_bootstrap_against_direct_pairs(self):
        groups = np.repeat(np.arange(4),2)
        y = np.array([1,0,0,1,1,1,0,0],bool)
        w = np.array([1,2,1,2,3,1,1,2],float)
        s = np.array([3,1,2,2,1,3,2,3])
        spec = dict(bootstrap_reps=300,permutation_reps=99)
        result = _resample(y,s,w,groups,spec,42)
        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(1)[0])
        values = []
        for _ in range(300):
            rows = np.concatenate([np.flatnonzero(groups==k) for k in rng.integers(4,size=4)])
            a,b = rows[y[rows]],rows[~y[rows]]
            if len(a) and len(b):
                wins = sum(w[i]*w[j]*((s[i]>s[j])+.5*(s[i]==s[j])) for i in a for j in b)
                values.append(wins/(w[a].sum()*w[b].sum()))
        self.assertEqual(result['bootstrap_valid'],len(values))
        np.testing.assert_allclose([result['ci95_low'],result['ci95_high']],np.quantile(values,[.025,.975]))
        self.assertIsNone(result['permutation_p'])
        self.assertIsNone(_resample(y,s,w,np.arange(8),spec,42)['permutation_p'])
        self.assertIsNone(_resample(y,s,np.ones(8),groups,spec,42)['permutation_p'])

    def test_two_sided_permutation_and_ties(self):
        y = np.arange(6)>=3
        def test(s):
            return _resample(y,s,np.ones(6),np.arange(6),dict(permutation_reps=4999),3)['permutation_p']
        # Two of the twenty equally likely assignments give perfect separation.
        self.assertAlmostEqual(test(y),.1,delta=.02)
        self.assertEqual(test(y),test(~y))
        self.assertEqual(test(np.ones(6)),1.)

    def test_group_isolation_and_flat_marginals(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            def source(name,offset):
                path = base/(name+'.root')
                event = np.repeat(np.arange(256),2)
                u,v = event%2,event//2%2
                with uproot.create(path) as f:
                    f.mktree('Events',dict(event=event+offset,label=event//4%2,
                        a=np.sqrt(u+.25),b=np.sqrt(v+.25),id_for_audit=event+offset,
                        first=np.ones(len(u)),passed=u^v,flat=event//8%2))
                return str(path)
            cfg = dict(run_dir=str(base/'out'),target='label',group_by=['event'],seed=45,
                development=[source('dev',0)],samples={'blind':[source('held',10000)]},
                cuts={'base':'first>0','XOR':'passed==1'},
                observables={k:dict(expr=k+'**2',bins=[0.,1.,2.]) for k in ('a','b')},
                shape_probe=dict(axes=['a','b'],selections=['XOR'],folds=4))
            # Instrument the real fit calls with event IDs, never give them to the trees.
            cfg['observables']['audit'] = dict(column='id_for_audit',bins=[0,11000])
            cfg['shape_probe']['axes'].append('audit')
            seen = []
            original = ExtraTreesClassifier.fit
            def audit(model,x,y,**kwargs):
                ids,counts = np.unique(x[:,-1],return_counts=True)
                self.assertTrue((ids<256).all() and (counts==2).all())
                seen.extend(ids.tolist())
                x = x.copy()
                x[:,-1] = 0
                return original(model,x,y,**kwargs)
            with patch.object(ExtraTreesClassifier,'fit',audit):
                result = run_evaluation(cfg)
            np.testing.assert_array_equal(np.bincount(np.asarray(seen,int)),np.full(256,3))
            for k in ('a','b'):
                bins = result['details'][-1]['distributions'][k]['signal']['bins']
                self.assertEqual([b['retention'] for b in bins],[.5,.5])
            for row in result['shape_probe']['samples']['blind']:
                self.assertEqual(row['auc'],1.)
            for row in result['shape_probe']['development']:
                self.assertEqual(row['mean_fold_auc'],1.)
            self.assertTrue((base/'out/shape_probe.csv').is_file())
            with self.assertRaisesRegex(ValueError,'event overlap'):
                run_evaluation(dict(cfg,run_dir=str(base/'overlap'),samples={'bad':[source('bad',20)]}))
            for key in ('label','event'):
                cfg['observables']['audit'] = dict(expr=key+' * 2',bins=[0,1])
                with self.assertRaisesRegex(ValueError,'probe axes'):
                    _config(cfg)

    def test_missing_support_signed_and_zero_weight(self):
        cfg = dict(seed=8,shape_probe=dict(axes=['u'],selections=['A'],folds=3))
        x = np.arange(60)
        w = np.ones(len(x))
        view = (x%2==0,x,{'nominal':w},{},{},{'u':x})
        decisions = {'A':x>=0}
        probes,summary = fit_probes(cfg,view,decisions)
        self.assertIsNone(summary[0]['mean_fold_auc'])
        self.assertIsNone(score_probes(cfg,view,decisions,probes)[0]['auc'])
        w[0] = 0
        self.assertEqual(score_probes(cfg,view,decisions,probes)[0]['events'],29)
        w[0] = -1
        self.assertEqual(score_probes(cfg,view,decisions,probes)[0]['reason'],'signed nominal weights')
        with self.assertRaisesRegex(ValueError,'nonnegative'):
            fit_probes(cfg,view,decisions)
