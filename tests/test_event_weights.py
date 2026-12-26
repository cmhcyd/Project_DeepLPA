import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from examples.supervised_wp_cpu_demo import sample, write_root
from main import train_supervised
from utils.event_weights import classification_loss, evaluation, fit_weights
from utils.supervised import _read, lock_threshold, predict_supervised, validate_config, verify_supervised_run
from utils.supervised_kfold import run_grouped_kfold


class EventWeights(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(tree_name='Events', features=['x', 'y'], group_by=['event'], target='label',
                        data={'train': ['unused']}, working_point={'efficiency': .6},
                        run_dir=str(self.root/'run'), epochs=1, batch_size=16)

    def test_event_calibration_and_candidate_sharing(self):
        cols = dict(event=np.array([2**55, 2**55, 2**55+1, 2**55+2]),
                    label=np.array([1, 1, 1, 0]), w=np.array([3., 3., 2., 1.]))
        roles = np.array(['validation']*4)
        scores = np.array([.1, .8, .6, .9])
        for unit, threshold, efficiency in [('event', .8, .6), ('candidate', .6, .7)]:
            cfg = validate_config(dict(self.cfg, event_weights=dict(evaluation_unit=unit,
                weight_distribution='divide_by_candidate_count', evaluation={'a':'w'})))
            w = np.array([3., 3., 2., 1.]) if unit == 'event' else np.array([1.5,1.5,2.,1.])
            wp = lock_threshold(cfg, scores, cols['label'], roles, w, cols)
            self.assertEqual(wp['threshold'], threshold)
            self.assertAlmostEqual(wp['achieved_efficiency'], efficiency)
            report, _ = evaluation(cfg, cols, roles=='validation', scores, scores>=threshold)
            self.assertAlmostEqual(report['a']['signal_efficiency'], efficiency)
            self.assertEqual(report['a']['yields']['signal']['before']['sumw2'], 13)
        cols['w'][1] = 7.
        with self.assertRaisesRegex(ValueError, 'within an event'):
            evaluation(cfg, cols, roles=='validation', scores, scores>=threshold)

    def test_loss_scale_and_zero_gradient(self):
        logits = torch.tensor([[1.,2.], [2.,3.], [2.,1.]], requires_grad=True)
        labels = torch.tensor([1,0,1])
        loss = torch.nn.CrossEntropyLoss(reduction='none')
        value = classification_loss(loss, logits, labels, torch.tensor([2.,0.,1.]))
        terms = loss(logits, labels)
        torch.testing.assert_close(value, (terms[0]*2 + terms[2])/3)
        value.backward()
        self.assertEqual(logits.grad[1].abs().sum().item(), 0.)
        with self.assertRaisesRegex(ValueError, 'unreduced'):
            classification_loss(torch.nn.CrossEntropyLoss(), logits, labels, torch.ones(3))

    def test_normalization_preserves_exact_rank(self):
        cols = {'w': np.array([1., 1., 7., 3.])}
        roles = np.array(['train', 'train', 'validation', 'validation'])
        for normalization in ('none', 'mean_one'):
            role = dict(expression='w', normalization=normalization)
            cfg = validate_config(dict(self.cfg, working_point={'efficiency':.7},
                model_selection=dict(metric='background_efficiency', efficiencies=[.7]),
                event_weights=dict(calibration=role, validation=role)))
            weights = fit_weights(cfg, cols, roles)
            np.testing.assert_array_equal(weights['selection'], [7,3])
            wp = lock_threshold(cfg, np.array([.1,.2,.9,.2]), np.ones(4), roles, weights['calibration'])
            self.assertEqual((wp['threshold'],wp['achieved_efficiency']), (.9,.7))

    def test_mixed_root_weights_and_integer_arithmetic(self):
        def source(start, dtype):
            fields = sample(start, 16)
            fields.update(w=np.full(16, 300, dtype=dtype), factor=np.full(16, 300, dtype='i2'),
                          a=np.ones(16, dtype='u4'), b=np.full(16, 2, dtype='u4'))
            return write_root(self.root/f'{start}.root',fields)
        cfg = validate_config(dict(self.cfg, data=dict(train=[source(0, 'i2')], test=[source(100,'f8')]),
            event_weights=dict(train=dict(expression='w*factor', normalization='none'),
                               evaluation={'nominal':'w', 'signed':'a-b'})))
        cols, _, roles, _, _ = _read(cfg)
        roles[8:16] = 'validation'
        np.testing.assert_array_equal(fit_weights(cfg,cols,roles)['train'], np.full(8,90000.))
        r, _ = evaluation(cfg,cols,roles=='test',np.ones(16),np.ones(16,bool))
        self.assertEqual(r['signed']['yields']['signal']['after']['sumw'], -8)
        self.assertIsNone(r['signed']['auc'])
        cfg['event_weights']['train']['expression'] = 'a-b'
        with self.assertRaisesRegex(ValueError, 'missing weight inputs'):
            fit_weights(cfg, cols, roles)
        cols, _, roles, _, _ = _read(cfg)
        roles[8:16] = 'validation'
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            fit_weights(cfg, cols, roles)

    def test_reject_bad_roles_and_leakage(self):
        for bad in ({'train':{'expression':'x'}}, {'validation':{'expression':'w', 'normalization':'oops'}},
                    {'evaluation':{}}, {'evaluation':{'a':'w.__class__'}}, {'seed':-1},
                    {'expected_yields':{'signal':30}}, {'bootstrap_reps':True}, {'training':{}}):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                validate_config(dict(self.cfg, event_weights=bad))
        with self.assertRaisesRegex(ValueError, 'requires group_by'):
            validate_config(dict(self.cfg, group_by=[], event_weights={'evaluation_unit':'event'}))
        for role in ('train','validation','calibration'):
            cfg = validate_config(dict(self.cfg, event_weights={role:{'expression':'w'}}))
            for bad in (-1., 0., np.nan):
                with self.subTest(role=role, bad=bad), self.assertRaises(ValueError):
                    fit_weights(cfg, {'w':np.full(4,bad)}, np.array(['train']*2+['validation']*2))

    def test_independent_role_inputs_and_replay(self):
        def dataset(start, name):
            fields = sample(start,64)
            fields[name] = np.repeat(1.+np.arange(32)%3, 2)
            return write_root(self.root/(name+'.root'), fields)
        self.cfg.update(data=dict(train=[dataset(0,'tw')], validation=[dataset(100,'vw')],
                                  test=[dataset(200,'ew')]),
                        working_point=dict(files=[dataset(300,'cw')], efficiency=.6),
                        model_selection=dict(metric='background_efficiency', efficiencies=[.5,.8],
                                             region=dict(column='mass',low=0.,high=.95)),
                        event_weights=dict(train={'expression':'tw * 2'}, validation={'expression':'vw'},
                            calibration={'expression':'cw'}, evaluation={'nominal':'ew','signed':'ew*weight'},
                            weight_distribution='divide_by_candidate_count', evaluation_unit='event',
                            seed=7, bootstrap_reps=15))
        result = train_supervised(self.cfg)
        run = self.root/'run'
        report = json.loads((run/'weights.json').read_text())
        self.assertEqual(report['distributions']['calibration']['entries'],32)
        self.assertEqual(report['evaluation']['nominal']['yields']['signal']['before']['entries'],16)
        self.assertIsNone(report['evaluation']['signed']['auc'])
        self.assertEqual(report['evaluation']['signed']['bootstrap']['reps'],15)
        m = verify_supervised_run(run)
        self.assertEqual(result['working_point']['source'], 'calibrate')
        self.assertEqual(result['working_point']['reference_count'],16)
        test = sample(200,64)
        with np.load(run/'predictions.npz') as saved, np.load(run/'splits.npz') as split:
            np.testing.assert_array_equal(predict_supervised(run, {'x':test['x'],'y':test['y']}),
                                          saved['probabilities'][split['role']=='test'])
            reference = saved['score'][split['role']=='calibrate'].reshape(-1,2).max(1)[1::2]
            passed = reference >= result['working_point']['threshold']
            self.assertAlmostEqual(result['working_point']['achieved_efficiency'],
                                   np.average(passed, weights=(1+np.arange(32)%3)[1::2]))
            val = split['role']=='validation'
            probs = saved['probabilities'][val]
            target = split['target'][val]
            vw = 1+np.arange(32)%3
            terms = -np.log(probs[np.arange(64),target])
            self.assertAlmostEqual(m['history'][0]['validation_loss'],
                                   np.mean(terms*np.repeat(vw/2,2)), places=6)
            inside = sample(100,64)['mass'] < .95
            scores = np.where(inside, probs[:,1], -np.inf).reshape(-1,2).max(1)
            signal = (target[::2]==1) & np.isfinite(scores)
            background = (target[::2]==0) & np.isfinite(scores)
            cuts = [max(t for t in scores[signal]
                        if vw[signal & (scores>=t)].sum() >= eff*vw[signal].sum()) for eff in (.5,.8)]
            loss = np.mean([vw[background & (scores>=cut)].sum()/vw[background].sum() for cut in cuts])
            self.assertAlmostEqual(m['history'][0]['selection_loss'],loss)
        self.cfg['data']['test'] = [write_root(self.root/'other.root', dict(test, x=-test['x'], ew=np.ones(64)))]
        again = train_supervised(dict(self.cfg, run_dir=str(self.root/'another')))
        self.assertEqual(again['working_point'], result['working_point'])
        self.assertEqual(verify_supervised_run(self.root/'another')['history'],m['history'])
        with (run/'weights.json').open('a') as file: file.write(' ')
        with self.assertRaisesRegex(ValueError, 'weight report'):
            verify_supervised_run(run)

    def test_unit_weights_and_rescaling(self):
        self.cfg['data'] = dict(train=[write_root(self.root/'train.root', sample(0,96))])
        def fit(name, **opts):
            folder = self.root/name
            result = train_supervised(dict(self.cfg, run_dir=str(folder), **opts))
            with np.load(folder/'predictions.npz') as pred:
                return result['working_point'], pred['score']
        for left,right in [(fit('old'), fit('ones', event_weights={})),
                           (fit('a', event_weights={'train':{'expression':'abs(weight)'}}),
                            fit('b', event_weights={'train':{'expression':'abs(weight)*19'}}))]:
            self.assertEqual(left[0],right[0])
            np.testing.assert_array_equal(left[1],right[1])

    def test_loss_roles_are_independent(self):
        self.cfg['data'] = dict(train=[write_root(self.root/'train.root', sample(0,96))])
        self.cfg['loss_args'] = {'weight': [1.,2.]}
        runs = {}
        for role in ('none', 'train', 'validation'):
            spec = {} if role == 'none' else {role: {'expression':'abs(weight)'}}
            folder = self.root/role
            train_supervised(dict(self.cfg, run_dir=str(folder), event_weights=spec))
            runs[role] = verify_supervised_run(folder)['history'][0]
        self.assertEqual(runs['none']['loss'], runs['validation']['loss'])
        self.assertNotEqual(runs['none']['validation_loss'], runs['validation']['validation_loss'])
        self.assertNotEqual(runs['none']['loss'], runs['train']['loss'])

    def test_held_out_grouped_metrics(self):
        self.cfg['data'] = dict(train=[write_root(self.root/'folds.root', sample(0,128))])
        self.cfg['event_weights'] = dict(evaluation={'nominal':'scale'},evaluation_unit='event')
        result = run_grouped_kfold(self.cfg, folds=2)
        signal = result['weighted']['nominal']['yields']['signal']
        self.assertEqual(signal['before']['sumw'],32)
        with np.load(self.root/'run/oof_predictions.npz') as data:
            self.assertEqual(signal['after']['sumw'],data['selected'].reshape(-1,2).max(1)[1::2].sum())
