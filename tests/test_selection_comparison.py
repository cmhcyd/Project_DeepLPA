import json
import unittest

import numpy as np

from utils.selection_comparison import compare_selections


class SelectionComparisonTest(unittest.TestCase):
    def test_counts_crossing_one_and_strata(self):
        result = compare_selections(
            [1, 1, 1, 1, 0, 0],
            [True, False, True, True, True, False],
            [True, True, False, False, False, True], 1,
            {"local": [True, True, False, False, True, False]},
            strata=["a", "a", "b", "b", "a", "b"],
            groups=[(2**60, 1), (2**60, 1), (2**60 + 1, 1),
                    (2**60 + 1, 1), (2**60 + 2, 1), (2**60 + 3, 1)],
            bootstrap_reps=80, seed=12)
        report = result["overall"]["local"]
        self.assertEqual(result["group_count"], 4)
        self.assertAlmostEqual(report["baseline_R"], 2 / 3)
        self.assertAlmostEqual(report["selected_R"], 2)
        self.assertAlmostEqual(report["delta_R"], 4 / 3)
        self.assertAlmostEqual(report["delta_abs_R_minus_1"], 2 / 3)
        self.assertEqual(report["counts"]["global"]["signal"]["gained"], 1)
        self.assertEqual(report["counts"]["global"]["signal"]["lost"], 2)
        self.assertEqual(report["counts"]["local"]["background"]["lost"], 1)
        self.assertEqual(result["strata"][0]["regions"]["local"]["counts"]
                         ["global"]["signal"]["denominator"], 2)
        json.dumps(result, allow_nan=False)

    def test_bootstrap_is_paired_and_reproducible(self):
        labels = np.array([1, 1, 1, 1, 0, 0])
        baseline = np.array([True, False, True, True, True, False])
        selected = np.array([True, True, False, False, False, True])
        local = np.array([True, True, False, False, True, False])
        groups = [2**60, 2**60, 2**60 + 1, 2**60 + 1, 2**60 + 2, 2**60 + 3]
        args = (labels, baseline, selected, 1, {"x": local})
        kwargs = dict(groups=groups, bootstrap_reps=100, seed=9)
        result = compare_selections(*args, **kwargs)
        self.assertEqual(result, compare_selections(*args, **kwargs))
        rng = np.random.default_rng(9)
        group_rows = [[0, 1], [2, 3], [4], [5]]
        delta_r, delta_abs = [], []
        for _ in range(100):
            rows = np.array([r for g in rng.integers(4, size=4) for r in group_rows[g]])
            sig = labels[rows] == 1
            loc = sig & local[rows]
            if not sig.any() or not loc.any():
                continue
            rates = []
            for selection in (baseline, selected):
                global_rate = selection[rows][sig].mean()
                rates.append(selection[rows][loc].mean() / global_rate if global_rate else None)
            if None not in rates:
                delta_r.append(rates[1] - rates[0])
                delta_abs.append(abs(rates[1] - 1) - abs(rates[0] - 1))
        bootstrap = result["overall"]["x"]["bootstrap"]
        for name, values in (("delta_R", delta_r), ("delta_abs_R_minus_1", delta_abs)):
            self.assertEqual(bootstrap[name]["valid"], len(values))
            np.testing.assert_allclose(bootstrap[name]["ci95"], np.quantile(values, [0.025, 0.975]))

    def test_undefined_and_validation(self):
        result = compare_selections([0, 0], [True, False], [False, True], 1,
                                    {"empty": [False, False]}, bootstrap_reps=10, seed=0)
        report = result["overall"]["empty"]
        self.assertIsNone(report["baseline_R"])
        self.assertIsNone(report["delta_abs_R_minus_1"])
        self.assertEqual(report["bootstrap"]["delta_R"], {"ci95": None, "valid": 0})
        self.assertIsNone(report["counts"]["local"]["background"]["selected_rate"])
        with self.assertRaises(ValueError):
            compare_selections([1], [1], [True], 1, {"x": [True]})


if __name__ == "__main__":
    unittest.main()
