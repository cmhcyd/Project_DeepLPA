import unittest

import numpy as np

from utils.model_selection import selection_loss, validate_model_selection


class ModelSelection(unittest.TestCase):
    def test_validate_and_copy_spec(self):
        spec = {
            "metric": "background_efficiency",
            "efficiencies": [0.45, 0.5, 0.55],
            "region": {"column": "mass", "low": 1.0, "high": 2.0},
        }
        result = validate_model_selection(spec)
        self.assertEqual(result, spec)
        self.assertIsNot(result, spec)
        for bad in (
            {},
            {"metric": "auc", "efficiencies": [0.5]},
            {"metric": "background_efficiency", "efficiencies": []},
            {"metric": "background_efficiency", "efficiencies": [0, 0.5]},
            {"metric": "background_efficiency", "efficiencies": [float("nan")]},
            {"metric": "background_efficiency", "efficiencies": [0.5], "extra": True},
            {"metric": "background_efficiency", "efficiencies": [0.5],
             "region": {"column": "mass", "low": 2, "high": 1}},
        ):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                validate_model_selection(bad)

    def test_rank_rounding_and_inclusive_ties(self):
        # 3 signal events: ceil(0.34 * 3) selects rank 2; ties are included.
        scores = np.array([0.9, 0.8, 0.5, 0.8, 0.5, 0.1])
        labels = np.array([1, 1, 1, 0, 0, 0])
        spec = {"metric": "background_efficiency", "efficiencies": [0.34, 0.67, 1.0]}
        self.assertAlmostEqual(selection_loss(scores, labels, 1, spec), (1 / 3 + 2 / 3 + 2 / 3) / 3)
        self.assertAlmostEqual(selection_loss(scores, labels.astype(bool), 1, spec), 5 / 9)

    def test_invalid_samples(self):
        spec = {"metric": "background_efficiency", "efficiencies": [0.5]}
        for scores, labels in (
            ([0.1, 0.2], [1, 1]),
            ([0.1, float("inf")], [1, 0]),
            ([[0.1], [0.2]], [1, 0]),
        ):
            with self.subTest(scores=scores, labels=labels), self.assertRaises(ValueError):
                selection_loss(scores, labels, 1, spec)

    def test_multiclass_one_vs_rest(self):
        scores = np.array([0.9, 0.95, 0.7, 0.6])
        labels = np.array([2, 1, 0, 2])
        spec = {"metric": "background_efficiency", "efficiencies": [0.5]}
        # Class 2's top-ranked event sets 50% signal efficiency; both other
        # classes are background and only the class-1 score passes the cut.
        self.assertEqual(selection_loss(scores, labels, 2, spec), 1 / 2)

    def test_decimal_rank_ceiling(self):
        scores = np.append(np.arange(100, dtype=float), 92.5)
        labels = np.append(np.ones(100, dtype=int), 0)
        spec = {"metric": "background_efficiency", "efficiencies": [0.07]}
        # Exact decimal rank is 7 (threshold 93), not float-rounded rank 8
        # (threshold 92); the background score 92.5 must therefore fail.
        self.assertEqual(selection_loss(scores, labels, 1, spec), 0)


if __name__ == "__main__":
    unittest.main()
