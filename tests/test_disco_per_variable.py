import unittest

import numpy as np
import torch

from utils.supervised import SubsetDisco, validate_config


def reference(x, y):
    def center(v):
        d = np.abs(v[:, None] - v[None, :])
        return d - d.mean(0)[None, :] - d.mean(1)[:, None] + d.mean()
    a, b = center(x), center(y)
    return (a*b).mean() / np.sqrt((a*a).mean() * (b*b).mean())


class PerVariableTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.arange(24) % 2
        self.values = np.column_stack((np.arange(24.) ** 1.5, np.sin(np.arange(24.))))
        self.values[3, 0] = np.nan
        self.values[5, 1] = np.nan
        self.logits = torch.tensor(np.column_stack((np.zeros(24), np.cos(np.arange(24.)))), requires_grad=True)
        self.spec = dict(mode='per_variable', protected=['a', 'b'], subset=1, score_class=1, max_samples=100, weights=[2., 3.])

    def term(self, spec=None):
        obj = SubsetDisco(spec or self.spec, self.labels, self.values, 42)
        return obj, obj.term(self.logits, torch.tensor(self.labels), torch.tensor(self.values))

    def test_reference_gradients_and_scaling(self):
        obj, term = self.term()
        scores = self.logits.softmax(1)[:, 1].detach().numpy()
        expected = 0.
        for j, weight in enumerate((.4, .6)):
            mask = (self.labels == 1) & np.isfinite(self.values[:, j])
            expected += weight * reference(scores[mask], self.values[mask, j])
        self.assertAlmostEqual(term.item(), expected, places=12)
        grad, = torch.autograd.grad(term, self.logits)
        self.assertTrue(torch.all(grad[self.labels == 0] == 0))
        self.assertGreater(grad.abs().sum().item(), 0)
        self.assertEqual(obj.variable_rows, [[11, 11]])
        self.spec['weights'] = [20., 30.]
        self.assertAlmostEqual(term.item(), self.term()[1].item(), places=12)

    def test_edge_cases_and_groups(self):
        self.values[:, 1] = 4.
        self.spec['weights'] = [1., 1.]
        obj, term = self.term()
        self.assertTrue(obj.groups[0]['variables'][1]['constant'])
        self.assertEqual(obj.variable_rows[0][1], 0)
        self.assertGreater(term.item(), 0)
        self.spec['weights'] = [0., 1.]
        self.values[:, 0] = np.nan
        self.assertEqual(self.term()[1].item(), 0.)
        self.spec['weights'] = [1., 0.]
        with self.assertRaisesRegex(ValueError, 'no valid training values'):
            self.term()
        self.values[1, 0] = 1.
        obj, term = self.term()
        self.assertEqual(term.item(), 0.)
        self.assertEqual(obj.variable_rows, [[0, 0]])
        self.values[:, 0] = np.arange(24.)
        self.spec['subset'] = 'each'
        obj, _ = self.term()
        self.assertEqual([g['classes'] for g in obj.groups], [[0], [1]])

    def test_joint_unchanged(self):
        spec = dict(subset=1, score_class=1, max_samples=100)
        a = self.term(spec)[1]
        b = self.term(dict(spec, mode='joint'))[1]
        self.assertEqual(a.item(), b.item())

    def test_cap_persistent_rng_and_multiclass(self):
        self.spec.update(subset='each', max_samples=4)
        self.labels = np.arange(24) % 3
        obj, first = self.term()
        self.assertEqual(obj.variable_rows, [[4, 4], [4, 4], [4, 4]])
        second = obj.term(self.logits, torch.tensor(self.labels), torch.tensor(self.values))
        other, repeated = self.term()
        self.assertEqual(first.item(), repeated.item())
        self.assertNotEqual(first.item(), second.item())
        self.assertEqual(other.variable_rows, [[4, 4], [4, 4], [4, 4]])

    def test_validation(self):
        config = dict(data={'train': ['x.root']}, features=['x'], target='y', run_dir='out')
        for weights in ([1], [-1, 2], [0, 0], [1, float('inf')]):
            config['disco'] = dict(mode='per_variable', protected=['a', 'b'], weights=weights)
            with self.assertRaises(ValueError): validate_config(config)
        config['disco'] = dict(protected=['a'], weights=[1])
        with self.assertRaises(ValueError): validate_config(config)
        config['disco'] = dict(mode='per_variable', protected=['a', 'b'], weights=[2, 3])
        self.assertEqual(validate_config(config)['disco']['weights'], [2, 3])


if __name__ == '__main__':
    unittest.main()
