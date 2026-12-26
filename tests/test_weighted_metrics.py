import json
import unittest

import numpy as np

from utils.weighted import evaluate_weights


class WeightedMetricsTests(unittest.TestCase):
    def setUp(self):
        self.signal = np.array([True, True, True, False, False, False])
        self.scores = np.array([.9, .7, .4, .8, .3, .1])
        self.selected = np.array([True, False, True, True, False, False])
        self.groups = np.array([0, 0, 1, 2, 2, 3])

    def evaluate(self, weights, **kwargs):
        return evaluate_weights(self.signal, self.scores, self.selected, weights,
                                self.groups, **kwargs)

    def test_event_statistics_and_probabilities(self):
        report = self.evaluate({'unit': np.ones(6)}, expected_yields={'signal': 30, 'background': 12})['unit']
        before = report['yields']['signal']['before']
        self.assertEqual((before['sumw'], before['sumw2'], before['neff']), (3, 5, 1.8))
        self.assertEqual(report['yields']['signal']['after']['sumw2'], 2)
        self.assertAlmostEqual(report['signal_efficiency'], 2 / 3)
        self.assertAlmostEqual(report['background_efficiency'], 1 / 3)
        self.assertAlmostEqual(report['purity'], 2 / 3)
        self.assertAlmostEqual(report['significance'], 20 / np.sqrt(24))
        self.assertTrue(all(np.isfinite(report['roc']['thresholds'])))
        self.assertGreater(report['auc'], .5)
        self.assertIsNone(self.evaluate({'unit': np.ones(6)})['unit']['significance'])

    def test_signed_and_zero_denominators(self):
        reports = self.evaluate({'signed': np.array([2., -2., 1., 1., 0., 0.]),
                                 'zero': np.zeros(6)}, bootstrap_reps=20)
        signed = reports['signed']
        stats = signed['yields']['signal']['before']
        self.assertEqual((stats['sumw'], stats['sumw2'], stats['negative_sumw']), (1, 1, -2))
        self.assertAlmostEqual(stats['cancellation'], .8)
        for key in ('roc', 'auc', 'signal_efficiency', 'background_efficiency', 'purity', 'significance'):
            self.assertIsNone(signed[key])
        self.assertNotIn('signal_efficiency', signed['bootstrap']['intervals'])
        self.assertIsNone(reports['zero']['auc'])
        self.assertIsNone(reports['zero']['signal_efficiency'])
        self.assertEqual(reports['zero']['bootstrap']['intervals']['signal_efficiency']['valid'], 0)
        json.dumps(reports, allow_nan=False)

    def test_shared_bootstrap_and_seed(self):
        weights = {'a': np.ones(6), 'b': np.ones(6) * 2}
        first = self.evaluate(weights, bootstrap_reps=100, seed=8)
        self.assertEqual(first, self.evaluate(weights, bootstrap_reps=100, seed=8))
        a = first['a']['bootstrap']['intervals']
        b = first['b']['bootstrap']['intervals']
        self.assertEqual(a['signal_efficiency'], b['signal_efficiency'])
        np.testing.assert_allclose(np.array(a['signal_before']['interval']) * 2,
                                   b['signal_before']['interval'])
        self.assertLess(a['signal_efficiency']['valid'], 100)
        self.assertNotEqual(first, self.evaluate(weights, bootstrap_reps=100, seed=9))

    def test_validation_and_empty(self):
        empty = evaluate_weights(np.array([], dtype=bool), [], np.array([], dtype=bool),
                                 {'w': []}, np.array([], dtype=int), bootstrap_reps=2)
        json.dumps(empty, allow_nan=False)
        with self.assertRaises(ValueError):
            evaluate_weights(self.signal, self.scores, self.selected, {'w': np.ones(6)},
                             np.array([0, 0, 2, 2, 3, 3]))
        with self.assertRaises(ValueError):
            self.evaluate({'w': np.full(6, np.nan)})


if __name__ == '__main__':
    unittest.main()
