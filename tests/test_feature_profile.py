import json
import unittest

import numpy as np

from utils.feature_profile import profile_features


class FeatureProfile(unittest.TestCase):
    def test_kinds_counts_and_json_serializability(self):
        x = np.array([
            [np.nan, 3, 0, 1, 0.1],
            [np.inf, 3, 1, 2, 0.2],
            [np.nan, 3, 0, 3, 0.3],
            [np.nan, 3, 1, 4, 0.4],
        ])
        profiles = profile_features(x, np.ones_like(x, dtype=bool),
                                    ['empty', 'constant', 'binary', 'integer', 'continuous'])
        self.assertEqual([item['kind'] for item in profiles],
                         ['empty', 'constant', 'binary', 'low-cardinality integer', 'continuous'])
        self.assertEqual((profiles[0]['valid'], profiles[0]['missing'], profiles[0]['distinct']), (0, 4, 0))
        self.assertEqual(profiles[1]['quantiles']['q50'], 3.0)
        self.assertEqual(profiles[3]['distinct'], 4)
        json.dumps(profiles, allow_nan=False)

    def test_outer_iqr_fence_outlier_fraction_and_mask(self):
        x = np.array([[0.], [1.], [2.], [3.], [100.], [np.nan]])
        mask = np.array([[True], [True], [True], [True], [True], [False]])
        result = profile_features(x, mask, ['value'])[0]
        self.assertEqual(result['valid'], 5)
        self.assertEqual(result['missing'], 1)
        self.assertEqual(result['outlier_fraction'], 0.2)

    def test_bad_matrix_or_names(self):
        with self.assertRaises(ValueError):
            profile_features(np.array([1, 2]), np.array([True, True]), ['x'])
        with self.assertRaises(ValueError):
            profile_features(np.ones((2, 1)), np.ones((2, 1), dtype=bool), [])


if __name__ == '__main__':
    unittest.main()
