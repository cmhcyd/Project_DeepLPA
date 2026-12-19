import unittest

import numpy as np

from utils.selection_comparison import compare_selections


class WorstValidityTest(unittest.TestCase):
    def test_each_model_and_paired_delta(self):
        labels = np.ones(4, dtype=int)
        baseline = np.array([True, False, False, False])
        selected = np.array([True, True, True, True])
        region = np.array([True, True, False, False])
        regions = {'first': region, 'second': ~region}
        result = compare_selections(labels, baseline, selected, 1, regions,
                                    bootstrap_reps=100, seed=7)['worst']['bootstrap']
        rng = np.random.default_rng(7)
        candidate_count = reference_count = 0
        for _ in range(100):
            rows = rng.integers(4, size=4)
            if not region[rows].any() or region[rows].all():
                continue
            candidate_count += 1
            reference_count += int(baseline[rows].any())
        self.assertGreater(candidate_count, reference_count)
        self.assertEqual(result['baseline']['valid'], reference_count)
        self.assertEqual(result['selected']['valid'], candidate_count)
        self.assertEqual(result['delta']['valid'], reference_count)
        self.assertEqual(result['selected']['ci95'], [0., 0.])
        alternative = compare_selections(labels, selected, selected, 1, regions,
                                         bootstrap_reps=100, seed=7)['worst']['bootstrap']
        self.assertEqual(result['selected'], alternative['selected'])
        swapped = compare_selections(labels, selected, baseline, 1, regions,
                                     bootstrap_reps=100, seed=7)['worst']['bootstrap']
        self.assertEqual(swapped['baseline'], result['selected'])
        self.assertEqual(swapped['selected'], result['baseline'])
        self.assertEqual(swapped['delta']['valid'], reference_count)


if __name__ == '__main__':
    unittest.main()
