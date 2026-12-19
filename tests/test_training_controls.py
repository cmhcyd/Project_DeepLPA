import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from utils.supervised import _fit, validate_config


class Model(torch.nn.Module):
    def __init__(self, in_dim, num_classes, task):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, x):
        return torch.stack((torch.zeros(len(x)), self.weight.expand(len(x))), dim=1)


def imported(name):
    return {'model': Model, 'torch.nn.CrossEntropyLoss': torch.nn.CrossEntropyLoss}[name]


def config(**options):
    return validate_config(dict(data={'train': ['unused.root']}, features=['x'], target='y',
                                run_dir='unused', model_class='model', epochs=4, lr=.1, **options))


def fit(cfg, path, values):
    path.mkdir()
    epochs = iter(values)
    def epoch(model, loader, optimizer, criterion, device, task, penalty=None):
        optimizer.step()
        with torch.no_grad(): model.weight.fill_(next(epochs))
        return 1., .5
    x = np.zeros((8, 1), dtype=np.float32)
    labels = np.ones(8, dtype=np.int64)
    roles = np.array(['train'] * 4 + ['validation'] * 2 + ['test', 'calibrate'])
    return _fit(cfg, x, labels, {}, roles, path, epoch, imported)


class TrainingControlTests(unittest.TestCase):
    def test_invalid_configuration(self):
        bad = [dict(optimizer={'name': 'RMSprop'}), dict(optimizer={'name': []}),
               dict(optimizer={'name': 'SGD', 'args': {'lr': .1}}),
               dict(optimizer={'name': 'Adam', 'args': {'nonsense': 1}}),
               dict(scheduler={'name': 'StepLR', 'args': {'step_size': 0}}),
               dict(scheduler={'name': 'ReduceLROnPlateau', 'args': {'mode': 'max'}}),
               dict(early_stopping={'patience': 0}), dict(early_stopping={'patience': 1, 'min_delta': -1})]
        for options in bad:
            with self.subTest(options=options), self.assertRaises(ValueError): config(**options)

    def test_checkpoint_early_stop_and_independent_runs(self):
        cfg = config(optimizer={'name': 'SGD', 'args': {'momentum': .9}},
                     early_stopping={'patience': 2, 'min_delta': .5})
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(2):
                scores, stats = fit(dict(cfg, seed=i), Path(tmp)/str(i), [1., 2., 1., 0.])
                self.assertEqual(stats['best_epoch'], 2)
                self.assertEqual(len(stats['history']), 3)
                self.assertEqual(stats['stop_reason'], 'early_stopping')
                self.assertFalse(stats['budget_exhausted_best_last'])
                self.assertAlmostEqual(scores[0, 1], torch.sigmoid(torch.tensor(2.)).item())

    def test_default_and_scheduling(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _, default = fit(config(), base/'default', [0., 1., 2., 3.])
            self.assertEqual(default['best_epoch'], 4)
            self.assertEqual(default['stop_reason'], 'epoch_budget')
            self.assertTrue(default['budget_exhausted_best_last'])
            self.assertEqual([r['lr'] for r in default['history']], [.1]*4)
            _, step = fit(config(optimizer={'name': 'AdamW'}, scheduler={'name': 'StepLR', 'args': {'step_size': 1, 'gamma': .5}}), base/'step', [0., 1., 2., 3.])
            np.testing.assert_allclose([r['lr'] for r in step['history']], [.1, .05, .025, .0125])
            _, plateau = fit(config(scheduler={'name': 'ReduceLROnPlateau', 'args': {'patience': 0, 'factor': .5}}), base/'plateau', [1., 1., 1., 1.])
            np.testing.assert_allclose([r['lr'] for r in plateau['history']], [.1, .1, .05, .025])


if __name__ == '__main__':
    unittest.main()
