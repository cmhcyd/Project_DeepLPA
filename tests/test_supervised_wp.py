import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import uproot

from examples.supervised_wp_cpu_demo import PROJECT, sample, write_root
from main import train_supervised
from utils.supervised import infer_supervised, lock_threshold, validate_config
from utils.weighted import weighted_histogram, compare_selections


class EventStatistics(unittest.TestCase):
    def test_signed_and_flow(self):
        x = [0, .4, 1, 2, 3, -1, np.nan]
        result = weighted_histogram(x, [0,1,2], weights=[1,-1,2,3,1,1,1], event_keys=[1,1,2,2,3,4,5])
        self.assertEqual(result['bins'][0], dict(entries=2,unique_events=1,sumw=0,sumw2=0))
        self.assertEqual(result['bins'][1]['sumw2'],25)
        for key in ('underflow','overflow','invalid'): self.assertEqual(result[key]['entries'],1)

    def test_paired(self):
        result = compare_selections([.2]*5, [0,1,2], [True,True,False,True,False],
            [True,False,True,False,True], weights=[4,-1,2,5,-2],event_keys=[1,1,1,2,3])
        first, empty = result['bins']
        self.assertEqual(first['paired_variance'],9+25+4)
        self.assertEqual(first['gained']['sumw'],-2)
        self.assertEqual(first['lost']['sumw'],5)
        self.assertIsNone(first['retention'])
        self.assertTrue(empty['zero_denominator'])
        self.assertIsNone(empty['retention_error'])
        nested = compare_selections([.2]*3,[0,1],[True]*3,[True,False,False],event_keys=[1,1,2])['bins'][0]
        self.assertAlmostEqual(nested['retention'],1/3)
        self.assertAlmostEqual(nested['retention_error'],np.sqrt(2)/9)


class WorkingPoint(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cfg = json.loads((PROJECT/'examples/supervised_wp.example.json').read_text())
        self.cfg['data'] = dict(train=[write_root(self.base/'input.root',sample())],
                                test=[write_root(self.base/'test.root',sample(500,128))])
        self.cfg['run_dir'] = str(self.base/'run')
        self.run_path = self.base/'run'

    def test_validation_threshold(self):
        r = train_supervised(self.cfg)
        wp = r['working_point']
        self.assertEqual(wp['source'],'validation')
        with np.load(self.run_path/'predictions.npz') as scores, np.load(self.run_path/'splits.npz') as split:
            positive = (split['role']=='validation') & (split['target']==1)
            self.assertEqual(wp['reference_count'],positive.sum())
            self.assertEqual(wp['achieved_efficiency'],scores['selected'][positive].mean())
            self.assertAlmostEqual(wp['threshold'],np.sort(scores['score'][positive])[-int(np.ceil(.9*positive.sum()))])
        self.cfg['data']['test'] = [write_root(self.base/'changed.root',dict(sample(500,128),x=np.ones(128)*1e6))]
        again = train_supervised(dict(self.cfg,run_dir=str(self.base/'other')))
        self.assertEqual(wp,again['working_point'])
        info = json.loads((self.run_path/'manifest.json').read_text())
        self.assertIn('utils/weighted.py',info['environment']['source_sha256'])
        self.assertEqual([m['seed'] for m in info['members']],[7,11])
        self.assertEqual(len(json.loads((self.run_path/'diagnostics.json').read_text())['rows']),4)

    def test_external_and_replay(self):
        fields = sample(2000,64)
        fields['label'][:] = 1
        self.cfg['working_point']['files']=[write_root(self.base/'external.root',fields)]
        wp = train_supervised(self.cfg)['working_point']
        self.assertEqual(wp['source'],'calibrate')
        self.assertEqual(wp['reference_count'],64)
        blind = write_root(self.base/'blind.root',{k:fields[k] for k in ('x','y')})
        replay = self.base/'replay.root'
        infer_supervised(self.run_path,[blind],replay)
        with uproot.open(replay) as f,np.load(self.run_path/'predictions.npz') as pred:
            for key in ('score','selected'):
                np.testing.assert_array_equal(f['Events']['supervised_'+key].array(library='np'),pred[key][-64:])

    def test_refuse_overlap(self):
        self.cfg['working_point']['files']=self.cfg['data']['test']
        with self.assertRaisesRegex(ValueError,'overlapping'): train_supervised(self.cfg)
        self.cfg['working_point']['files']=[write_root(self.base/'overlap.root',sample())]
        with self.assertRaisesRegex(ValueError,'event overlap'): train_supervised(self.cfg)

    def test_no_reference_class(self):
        fields = sample(900,16)
        fields['label'][:] = 0
        self.cfg['working_point']['files']=[write_root(self.base/'empty.root',fields)]
        with self.assertRaisesRegex(ValueError,'no pos_class'): train_supervised(self.cfg)

    def test_fixed_and_ties(self):
        with self.assertRaisesRegex(ValueError,'conflicting'): validate_config(dict(self.cfg,threshold=.1))
        self.cfg.update(pos_class=0,working_point=dict(efficiency=.5))
        wp = lock_threshold(self.cfg,np.array([.9,.8,.8,.1,.2]),np.array([0,0,0,0,1]),np.array(['validation']*5))
        self.assertEqual(wp['threshold'],.8)
        self.assertEqual(wp['achieved_efficiency'],.75)
        del self.cfg['working_point']
        self.assertEqual(validate_config(self.cfg)['threshold'],.5)
        fixed = train_supervised(dict(self.cfg,threshold=.75))
        self.assertEqual(fixed['working_point']['threshold'],.75)
