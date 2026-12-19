import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import uproot

from main import train_supervised
from utils.decorrelation import ConditionalQuantileCalibrator, disco_loss
from utils.supervised import SubsetDisco, predict_supervised, validate_config

ROOT = Path(__file__).resolve().parents[1]


class FeedbackTests(unittest.TestCase):
    def test_rng(self):
        torch.manual_seed(709)
        scores = torch.rand(2048, requires_grad=True)
        z = torch.randn(2048, 6)
        def active(g=None):
            grad, = torch.autograd.grad(disco_loss(scores, z, generator=g), scores)
            self.assertTrue(torch.isfinite(grad).all())
            return set(torch.where(grad != 0)[0].tolist())
        generator = torch.Generator().manual_seed(709)
        first = active()
        self.assertEqual(len(first), 512)
        self.assertLess(len(first & active()), 512)
        self.assertLess(len(active(generator) & active(generator)), 512)

    def test_calibrator_flags(self):
        c = ConditionalQuantileCalibrator(2, 5).fit(np.arange(20.), np.arange(20.))
        np.testing.assert_allclose(c.transform([5,5], [-100.,100.]), [.6,0])
        self.assertEqual((c.out_of_support_count, c.fallback_count), (2,0))
        c.fit(np.arange(20.), np.tile(np.arange(20.)[:, None], (1,2)))
        c.transform([5]*5, [[0,0],[19,19],[10,-1],[np.nan,0],[0,15]])
        np.testing.assert_array_equal(c.out_of_support_mask, [0,0,1,0,0])
        np.testing.assert_array_equal(c.invalid_mask, [0,0,0,1,0])
        np.testing.assert_array_equal(c.fallback_mask, [0,0,1,1,1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'cal.npz'
            c.save(path)
            obj = ConditionalQuantileCalibrator.load(path)
            self.assertEqual((obj.out_of_support_count,obj.invalid_count,obj.fallback_count),(1,1,3))
            obj.transform([5], [[0,0]])
            self.assertEqual((obj.out_of_support_count,obj.invalid_count,obj.fallback_count),(0,0,0))

    def test_subset(self):
        labels = np.arange(40)%2
        z = np.random.default_rng(77).normal(size=(40,6))
        z[3,0] = np.nan
        logits = torch.randn(40,2, requires_grad=True)
        spec = dict(subset=1, score_class=1, max_samples=12)
        def term():
            d = SubsetDisco(spec, labels, z, 42)
            return d, d.term(logits, torch.tensor(labels), torch.tensor(z))
        d, loss = term()
        self.assertEqual(d.rows, [12])
        self.assertEqual(d.groups[0]['count'], 19)
        grad, = torch.autograd.grad(loss, logits)
        self.assertTrue((grad[labels==0] == 0).all())
        self.assertGreater(grad.abs().sum().item(),0)
        z[labels==0] += 100
        self.assertEqual(loss.item(), term()[1].item())
        for subset, rows in [(0,[20]), ('each',[20,19]), ([1,0],[39]), ('all',[39])]:
            spec.update(subset=subset, score_class=0, max_samples=512)
            d, _ = term()
            self.assertEqual(d.rows, rows)
        spec.update(subset=1)
        d = SubsetDisco(spec, labels, z, 42)
        self.assertEqual(d.term(logits[:4],torch.tensor(labels[:4]),torch.tensor(z[:4])).item(),0.)
        self.assertEqual(d.rows,[0])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cfg = json.loads((ROOT/'examples/supervised_config.example.json').read_text())
        self.run = self.base/'supervised_run'
        self.cfg['run_dir'] = str(self.run)
        self.cfg['data']['train'] = [str(self.base/'train.root')]
        i = np.arange(160)
        self.fields = dict(label=i%2, quality=np.ones(160), momentum=i*1., mass=i*.2, energy=i*.3,
                           event=2**55+i, tag=np.where(i<10,2,np.where(i<15,-1,1)), source=i%3)
        self.write('train',self.fields)

    def write(self, name, fields):
        path = self.base/f'{name}.root'
        with uproot.recreate(path) as f: f.mktree('Events', fields)
        return str(path)

    def test_cli(self):
        cmd = [sys.executable, str(ROOT/'main.py'), '--config', str(ROOT/'examples/supervised_config.example.json')]
        result = subprocess.run(cmd, cwd=self.base, capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        info = json.loads((self.run/'manifest.json').read_text())
        self.assertEqual(info['counts'],dict(train=116,validation=29,eval_only=10,exclude=5))
        self.assertGreater(info['history'][0]['penalty_rows'],0)
        with np.load(self.run/'splits.npz') as split:
            np.testing.assert_array_equal(split['group_event'],self.fields['event'])
            active = (split['role']=='train') & (split['target']==1)
            self.assertAlmostEqual(info['disco_groups'][0]['center'][0], self.fields['mass'][active].mean())
        with np.load(self.run/'predictions.npz') as output:
            np.testing.assert_array_equal(output['probabilities'],predict_supervised(self.run,self.fields))
        conflict = subprocess.run(cmd+['--threshold','0.4'], cwd=self.base,capture_output=True,text=True)
        self.assertIn('unrecognized arguments',conflict.stderr)

    def test_external_map_and_roles(self):
        source = self.base/'roles.json'
        source.write_text(json.dumps([dict(source=0,tag=1,role='train'),dict(source=1,tag=1,role='eval_only')]))
        self.cfg['audit']['mapping'] = dict(source='source',tag='tag',file=str(source))
        train_supervised(self.cfg)
        report = json.loads((self.run/'audit.json').read_text())
        self.assertGreater(report['unknown_count'],0)
        self.assertTrue(all(r['values'][:2]==[0,1] for r in report['final'] if r['role']=='train'))

    def test_forbidden(self):
        self.cfg['selection'].pop('eval_only')
        with self.assertRaisesRegex(ValueError,'forbidden training'): train_supervised(self.cfg)
        self.assertFalse((self.run/'model.pt').exists())
        self.assertEqual(json.loads((self.run/'audit.json').read_text())['forbid_counts'],[5])

    def test_overlap(self):
        self.cfg['data']['test'] = [self.write('other',self.fields)]
        with self.assertRaisesRegex(ValueError,'overlap'): train_supervised(self.cfg)

    def test_default_model_group_split(self):
        for key in ('model_class','model_args','loss_class','loss_args','disco','selection','audit'):
            del self.cfg[key]
        self.cfg['data']['train'].append(self.write('copy',self.fields))
        self.cfg['pos_class'] = 0
        train_supervised(self.cfg)
        with np.load(self.run/'splits.npz') as split:
            np.testing.assert_array_equal(split['role'][:160],split['role'][160:])
        with np.load(self.run/'predictions.npz') as scores:
            np.testing.assert_array_equal(scores['probabilities'][:,0],scores['score'])

    def test_eval_overlap(self):
        self.cfg['data']['train'].append(self.write('duplicate',dict(self.fields,tag=np.ones(160,dtype=int))))
        with self.assertRaisesRegex(ValueError,'overlap'): train_supervised(self.cfg)

    def test_feature_isolation(self):
        for key in ['event','source','label','tag','mass']:
            self.cfg['derived'] = [dict(name='tmp',expr=key+'+1'),dict(name='x',expr='tmp*2')]
            self.cfg['features'] = ['x']
            with self.assertRaisesRegex(ValueError,'restricted'): validate_config(self.cfg)
        with self.assertRaisesRegex(ValueError,'unknown'): validate_config(dict(self.cfg,typo=3))

    def test_external_splits_and_zero_lambda(self):
        for j, role in enumerate(['validation','test'],1):
            self.cfg['data'][role]=[self.write(role,dict(self.fields,event=self.fields['event']+j*1000,
                                                         momentum=self.fields['momentum']+1000))]
        self.cfg['disco']['lambda']=0
        train_supervised(self.cfg)
        with np.load(self.run/'scaler.npz') as scaler:
            self.assertEqual(scaler['mean'][0,1],np.arange(15,160).mean())
        del self.cfg['disco']
        self.cfg['run_dir']=str(self.base/'off')
        train_supervised(self.cfg)
        with np.load(self.run/'predictions.npz') as a,np.load(self.base/'off/predictions.npz') as b:
            np.testing.assert_array_equal(a['score'],b['score'])
