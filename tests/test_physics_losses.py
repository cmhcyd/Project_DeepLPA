from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from examples.supervised_wp_cpu_demo import sample, write_root
from main import train_supervised
from strategy import Strategy, register_strategy
from utils.physics_losses import PhysicsLosses
from utils.supervised import predict_supervised, validate_config, verify_supervised_run


class PhysicsLossTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.config = dict(tree_name='Events', data={'train':['train.root']}, features=['x','y'],
            target='label', group_by=['event'], epochs=2, run_dir=str(self.base/'run'),
            physics_losses={'mass':dict(strategy='background_moment',coefficient=2.,auxiliary_columns=['mass'])})

    def test_restricted_and_invalid_terms(self):
        for update in (dict(features=['mass']),dict(features=['hidden'],derived=[
                dict(name='m',expr='abs(mass)'),dict(name='hidden',expr='m+x')]),
                dict(physics_losses={}),dict(physics_losses={'a':dict(strategy='cwola',coefficient=1)}),
                dict(physics_losses={'a':dict(strategy='background_moment',coefficient=True)})):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_config(dict(self.config,**update))

    def test_direct_weighted_gradient_and_degenerate_batch(self):
        cfg = validate_config(self.config)
        cols = dict(event=np.arange(4),mass=np.array([1.,3.,7.,10.]))
        objective = PhysicsLosses(cfg,cols,np.ones(4,bool))
        z = torch.tensor([[1.,0.],[0.,2.],[.2,.4],[1.,3.]],dtype=torch.double,requires_grad=True)
        labels = torch.tensor([0,0,1,0])
        weights = torch.tensor([1.,3.,5.,0.])
        def value(logits):
            return objective(logits.sum()*0, logits, logits, labels, torch.arange(4), weights)
        # Two positive-weight background rows: covariance^2 / variance = p*q*(s1-s2)^2.
        ref = 2*.25*.75*(z.softmax(1)[0,1]-z.softmax(1)[1,1])**2
        torch.testing.assert_close(value(z),ref)
        self.assertTrue(torch.autograd.gradcheck(value,(z,)))
        labels.fill_(1)
        self.assertTrue(torch.equal(torch.autograd.grad(value(z),z)[0],torch.zeros_like(z)))

    def test_registered_terms_training_only_and_replay(self):
        rows = []
        class Probe(Strategy):
            def compute_loss(self, model, batch, *, generator=None):
                assert model(batch['features']) is batch['logits']
                assert set(batch['auxiliary_columns'])=={'row'}
                idx = batch['auxiliary_columns']['row']
                assert torch.equal(batch['group_ids'],idx//2)
                assert torch.equal(batch['event_weights'],1+(idx//4)%2)
                rows.extend(idx.tolist())
                return (batch['predictions'][:,1]**2).mean()
        register_strategy('test_physics_probe', Probe)
        train = sample(n=128)
        train['row'] = np.arange(128)
        validation = sample(400,64)
        del validation['mass']
        self.config['data'] = dict(train=[write_root(self.base/'train.root',train)],
                                   validation=[write_root(self.base/'val.root',validation)])
        self.config['physics_losses']['probe'] = dict(strategy='test_physics_probe',coefficient=.3,
                                                       auxiliary_columns=['row'])
        self.config['event_weights'] = dict(train=dict(expression='1 + period',normalization='none'))
        self.config['disco'] = {'protected':['mass'],'subset':0,'lambda':.1}
        train_supervised(self.config)
        self.assertEqual(sorted(rows),sorted(list(range(128))*2))
        run = self.base/'run'
        result = verify_supervised_run(run)
        self.assertEqual(result['raw_features'],['x','y'])
        for h in result['history']:
            terms = h['physics_losses']
            self.assertAlmostEqual(h['loss'],h['classification_loss']+.1*h['penalty_loss']+
                                   2*terms['mass']+.3*terms['probe'],places=6)
        scores = predict_supervised(run,{k:validation[k] for k in ('x','y')})
        with np.load(run/'predictions.npz') as saved:
            np.testing.assert_array_equal(scores,saved['probabilities'][-64:])
        (run/'losses.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'loss plot'):
            verify_supervised_run(run)
