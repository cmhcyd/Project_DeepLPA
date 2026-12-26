import json
import math
from decimal import Decimal, localcontext
import unittest

from utils.working_points import physics_metrics, scan_working_points


class WorkingPointsTest(unittest.TestCase):
    def setUp(self):
        self.signal = [True, True, False, False]
        self.scores = [5., 2., 2., -3.]
        self.weights = [0.1, 0.2, 1., 3.]

    def scan(self, spec, **kwargs):
        return scan_working_points(self.signal, self.scores, self.weights, spec, **kwargs)

    def test_ties_decimal_target_and_rejection(self):
        result = self.scan({'objective': 'signal_efficiency', 'target': 1.})
        self.assertEqual(result['threshold'], 2.)
        self.assertEqual(result['scan']['threshold'][1:], [5., 2., -3.])
        self.assertAlmostEqual(result['background_efficiency'], 0.25)
        result = self.scan({'objective': 'signal_efficiency', 'target': 1 / 3})
        self.assertEqual(result['threshold'], 5.)
        result = self.scan({'objective': 'background_rejection', 'target': .75})
        self.assertEqual(result['threshold'], 2.)
        json.dumps(result, allow_nan=False)

    def test_fixed_and_empty(self):
        self.assertEqual(self.scan({'objective': 'fixed', 'threshold': 3.})['signal_efficiency'], 1 / 3)
        self.assertEqual(self.scan({'objective': 'fixed', 'threshold': 100.})['signal_efficiency'], 0.)
        self.assertEqual(self.scan({'objective': 'fixed', 'threshold': -100.})['background_efficiency'], 1.)
        result = self.scan({'objective': 'signal_efficiency', 'target': 0.})
        self.assertGreater(result['threshold'], 5.)

    def test_metrics_and_fom(self):
        m = physics_metrics(.5, .25, {'signal': 20., 'background': 16.}, a=2., background_relative_uncertainty=0.)
        self.assertEqual(m['expected_signal'], 10.)
        self.assertEqual(m['expected_background'], 4.)
        self.assertAlmostEqual(m['s_over_sqrt_sb'], 10 / math.sqrt(14))
        self.assertEqual(m['s_over_sqrt_b'], 5.)
        self.assertAlmostEqual(m['punzi'], 1 / 6)
        self.assertAlmostEqual(m['asimov'], math.sqrt(2 * (14 * math.log(3.5) - 10)))
        self.assertEqual(m['asimov_sys'], m['asimov'])
        m = physics_metrics(.5, .25, {'signal': 20., 'background': 16.}, background_relative_uncertainty=.2)
        self.assertAlmostEqual(m['asimov_sys'], 3.4595707043942396)
        m = physics_metrics(1., 0., {'signal': 20., 'background': 16.}, background_relative_uncertainty=.2)
        self.assertIsNone(m['s_over_sqrt_b'])
        self.assertIsNone(m['asimov'])
        self.assertIsNone(m['asimov_sys'])
        result = self.scan({'objective': 's_over_sqrt_b'}, expected_yields={'signal': 20., 'background': 16.})
        self.assertEqual(result['threshold'], 2.)
        json.dumps(result, allow_nan=False)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.scan({'objective': 'asimov'})
        with self.assertRaises(ValueError):
            scan_working_points(self.signal, self.scores, [-1., 2., 1., 1.], {'objective': 'fixed', 'threshold': 0.})
        with self.assertRaises(ValueError):
            scan_working_points(self.signal, self.scores, [0., 0., 1., 1.], {'objective': 'fixed', 'threshold': 0.})
        with self.assertRaises(ValueError):
            self.scan({'objective': 'fixed', 'threshold': 0., 'extra': 1})
        with self.assertRaises(ValueError):
            scan_working_points([True, False], [2., 1.], [1., 1.], {'objective': 'asimov'}, expected_yields={'signal': 1., 'background': 0.})

    def test_extreme_endpoint_weights(self):
        signal = [True, False, True, False]
        scores = [4., 3., 2., 1.]
        weights = [1e200, 1e-200, 1e-200, 1e200]
        result = scan_working_points(signal, scores, weights, {'objective': 'signal_efficiency', 'target': 1.})
        self.assertEqual(result['threshold'], 2.)
        result = scan_working_points(signal, scores, weights, {'objective': 'background_rejection', 'target': 1.})
        self.assertEqual(result['threshold'], 4.)

    def test_independent_poisson_profile(self):
        # Direct on/off likelihood under the best fit and the no-signal fit.
        with localcontext() as ctx:
            ctx.prec = 75
            for b in (Decimal('0.2'), Decimal('1e3'), Decimal('1e7')):
                for ratio in ('1e-10', '9e-6', '1e-5', '0.8', '30'):
                    s = b * Decimal(ratio)
                    n = s + b
                    for frac in ('0.0001', '0.1', '1.0'):
                        control = 1 / Decimal(frac)**2
                        tau = control / b
                        null = (n + control) / (1 + tau)
                        q = 2*(n*(n/null).ln() + control*(control/(tau*null)).ln())
                        known = 2*(n*(n/b).ln() - s)
                        m = physics_metrics(1., 1., dict(signal=float(s),background=float(b)),
                                            background_relative_uncertainty=float(frac))
                        self.assertTrue(math.isclose(m['asimov'],float(known.sqrt()),rel_tol=1e-9))
                        self.assertTrue(math.isclose(m['asimov_sys'],float(q.sqrt()),rel_tol=1e-9))

    def test_sparse_background_guard_counts_events_not_candidates(self):
        labels = [True]*5 + [False]*11
        scores = [.99,.98,.97,.6,.59,.996,.97]+[.61]*3+[.1]*6
        weights = [1.]*5+[.5,.5]+[1.]*9
        groups = [0,1,2,3,4,5,5]+list(range(6,15))
        def point(minimum):
            return scan_working_points(labels,scores,weights,
                {'objective':'s_over_sqrt_b','min_background_neff':minimum},
                groups=groups,expected_yields={'signal':10,'background':100})
        loose = point(0)
        self.assertEqual((loose['threshold'],loose['background_neff']),(.97,1.))
        guarded = point(2)
        self.assertEqual((guarded['threshold'],guarded['background_neff']),(.59,4.))
        self.assertEqual(guarded['scan'], loose['scan'])
        with self.assertRaisesRegex(ValueError,'min_background_neff'):
            point(11)
        with self.assertRaises(ValueError):
            point(-1)

    def test_vector_foms_match_scalar(self):
        yields = {'signal': 20., 'background': 16.}
        for objective, extra in [('s_over_sqrt_sb', {}), ('s_over_sqrt_b', {}),
                                 ('punzi', {'a': 2.}), ('asimov', {}),
                                 ('asimov_sys', {'background_relative_uncertainty': .2})]:
            result = self.scan({'objective': objective, **extra}, expected_yields=yields)
            for se, be, value in zip(result['scan']['signal_efficiency'], result['scan']['background_efficiency'], result['scan']['value']):
                expected = physics_metrics(se, be, yields, **extra)[objective]
                if expected is None:
                    self.assertIsNone(value)
                else:
                    self.assertAlmostEqual(value, expected)


if __name__ == '__main__':
    unittest.main()
