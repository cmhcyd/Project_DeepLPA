import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import uproot

from utils.evaluate import run_evaluation


class ExternalScores(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.config = dict(target='label',group_by=['event'],evaluation_unit='event',
            development=[self.source('dev',0)],samples={'test':[self.source('held',100)]},
            cuts={'first':'x > 0','final':'y > 0'}, weights={'nominal':'w','alternate':'alt'},
            models={'BDT':dict(score='score',working_point=dict(objective='signal_efficiency',target=.6)),
                    'NN':dict(score='nn',working_point=dict(objective='fixed',threshold=0.))},
            bootstrap_reps=40,seed=7,expected_yields={'signal':10,'background':100},
            run_dir=str(self.base/'out'))

    def source(self, name, start, shift=0.):
        fields = dict(event=2**55+start+np.repeat(np.arange(4),2),label=np.repeat([1,1,0,0],2),
                      w=np.repeat([3.,2.,4.,1.],2), score=np.array([2.,1.,0.,-1.,2.,-2.,1.,0.])+shift,
                      nn=np.array([-1.,.2,.5,.1,-1.,-2.,-3.,-1.]))
        if name!='dev':
            fields.update(x=np.array([1,0,1,0,0,0,1,0]),y=np.array([0,1,1,0,1,0,1,0]),
                          alt=np.repeat([1.,1.,2.,-1.],2),period=np.repeat([1,1,1,2],2))
        path = self.base/(name+'.root')
        with uproot.create(path) as root:
            root.mktree('Events',fields)
        return str(path)

    def test_held_out_cutflow_and_paired_differences(self):
        r = run_evaluation(self.config)
        self.assertEqual(r['working_points']['BDT']['threshold'],2.)
        self.assertEqual(r['baseline'],'final')
        rows = {a['selection']:a for a in r['rows'] if a['weight']=='nominal'}
        # The first signal event has two candidates passing different cuts.
        self.assertEqual(rows['first']['signal_after'],5.)
        self.assertEqual(rows['final']['signal_after'],2.)
        self.assertEqual(rows['final']['signal_step_efficiency'],.4)
        self.assertEqual(rows['BDT']['signal_efficiency'],.6)
        self.assertEqual(rows['BDT']['expected_background'],80)
        self.assertEqual(rows['BDT']['delta_signal'],1)
        self.assertEqual(rows['BDT']['delta_signal_variance'],13)
        self.assertEqual(rows['BDT']['delta_background_variance'],17)
        self.assertEqual(rows['NN']['background_after'],0)
        self.assertIsNone(rows['NN']['asimov'])
        detail = r['details'][r['rows'].index(rows['BDT'])]
        self.assertEqual(detail['bootstrap']['intervals']['delta_signal']['valid'],40)
        self.assertEqual(json.loads((self.base/'out/report.json').read_text()),r)
        with (self.base/'out/cutflow.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))),10)
        with self.assertRaises(FileExistsError):
            run_evaluation(self.config)
        changed = run_evaluation(dict(self.config,run_dir=str(self.base/'changed'),
                                     samples={'test':[self.source('other',100,100.)]}))
        self.assertEqual(r['working_points'],changed['working_points'])
        self.assertNotEqual(r['rows'],changed['rows'])

    def test_fixed_only_regions_and_signed_semantics(self):
        cfg = dict(self.config,development=[],models={'NN':self.config['models']['NN']},
                   cuts={}, bootstrap_reps=0, strata=['period'], regions={'empty':'x>5'},
                   observables={'period':{'column':'period','bins':[0,1.5,3]}})
        r = run_evaluation(cfg)
        self.assertEqual(r['empty_regions'],[dict(sample='test',region='empty')])
        self.assertEqual(r['working_points']['NN']['scan']['threshold'],[])
        self.assertEqual({row['region'] for row in r['rows']},{'all','period=1','period=2'})
        for row,detail in zip(r['rows'],r['details']):
            if row['weight']=='alternate':
                self.assertTrue(row['signed'])
                self.assertIsNone(row['signal_efficiency'])
                self.assertIsNone(detail['distributions']['period']['signal']['bins'][0]['retention'])
            if row['region']!='all':
                self.assertNotIn('expected_signal',row)

    def test_joint_distortion_invisible_to_marginals(self):
        # Both projections are flat, but the off-diagonal signal is lost.
        path = self.base/'grid.root'
        with uproot.create(path) as f:
            f.mktree('Events',dict(label=np.repeat([1,0],4), event=np.arange(8),
                u=np.tile([0.,0.,1.,1.],2), v=np.tile([0.,1.,0.,1.],2),
                score=np.array([1,0,0,1,1,1,1,1]), w=np.array([1,1,1,1,1,1,1,-1])))
        cfg = dict(self.config, development=[],samples={'grid':[str(path)]},cuts={},
            models={'A':dict(score='score',working_point=dict(objective='fixed',threshold=.5))},
            weights={'nominal':'1','signed':'w'},strata=[],bootstrap_reps=0,
            observables={k:dict(column=k,bins=[0,.5,1]) for k in ('u','v')},
            joint_observables={'uv':['u','v']})
        r = run_evaluation(cfg)
        nominal,signed = r['details'][-2:]
        for axis in ('u','v'):
            bins = nominal['distributions'][axis]['signal']['bins']
            self.assertEqual([b['retention'] for b in bins],[.5,.5])
        grid = nominal['joint']['uv']
        self.assertEqual([c['efficiency'] for c in grid['signal']['cells']], [1,0,0,1])
        self.assertEqual(grid['signal']['max_relative_deviation'],1.)
        self.assertEqual(grid['background']['max_relative_deviation'],0.)
        self.assertEqual(grid['signal']['outside'],0)
        self.assertIsNone(signed['joint']['uv']['signal']['efficiency'])
        self.assertTrue(all(c['efficiency'] is None for c in signed['joint']['uv']['signal']['cells']))

    def test_leakage_and_missing_calibration(self):
        for extra,reason in [({'development':[]},'require development'),
                             ({'samples':{'copy':self.config['development']}},'duplicate ROOT'),
                             ({'samples':{'a':[self.source('overlap',1)]}},'event overlap'),
                             ({'group_by':[]},'require group_by'),
                             ({'cuts':{'truth':'label == 1'}},'target label'),
                             ({'weights':{'nominal':'-w'}},'nonnegative')]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                run_evaluation(dict(self.config,**extra))
            self.assertFalse((self.base/'out').exists())
