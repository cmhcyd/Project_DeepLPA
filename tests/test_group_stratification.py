import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import uproot
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.group_split import split_event_groups


class GroupStratificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name) / 'events.root'
        self.keys = np.repeat(np.arange(12, dtype=np.int64), 2)
        with uproot.recreate(self.file) as output:
            output.mktree('Tree1', {'event': self.keys})

    def split(self, labels, classes=2, pos=0, ratio=0.5):
        return split_event_groups([self.file], 'Tree1', 'event', ratio, 42,
                                  len(self.keys), labels=labels, num_classes=classes, pos_class=pos)

    def check_disjoint(self, train, val):
        self.assertFalse(set(self.keys[train]) & set(self.keys[val]))
        self.assertEqual(sorted(np.r_[train, val]), list(range(len(self.keys))))

    def test_binary_positive_any_and_cross_candidate_groups(self):
        labels = np.tile([1, 1], 12)
        labels[::4] = 0
        with patch('utils.group_split.train_test_split', wraps=train_test_split) as call:
            train, val = self.split(labels)
        np.testing.assert_array_equal(call.call_args.kwargs['stratify'], np.arange(12) % 2 == 0)
        self.check_disjoint(train, val)
        self.assertEqual(sum(np.any(labels[self.keys == key] == 0) for key in set(self.keys[val])), 3)
        a, b = self.split(labels)
        np.testing.assert_array_equal(train, a)
        np.testing.assert_array_equal(val, b)

    def test_multiclass_majority_and_deterministic_ties(self):
        pairs = ((0, 1), (1, 1), (2, 2))
        labels = np.array([x for g in range(12) for x in pairs[g % 3]])
        expected = np.arange(12) % 3
        with patch('utils.group_split.train_test_split', wraps=train_test_split) as call:
            train, val = self.split(labels, classes=3)
        np.testing.assert_array_equal(call.call_args.kwargs['stratify'], expected)
        self.check_disjoint(train, val)

    def test_insufficient_group_class_or_subset_falls_back(self):
        for labels, ratio in ((np.array([0, 0] + [1] * 22), 0.5),
                              (np.repeat(np.arange(12) % 2, 2), 0.05),
                              (np.repeat(np.arange(12) % 2, 2), 0.90)):
            with self.subTest(ratio=ratio), contextlib.redirect_stdout(io.StringIO()) as out:
                train, val = self.split(labels, ratio=ratio)
                self.assertIn('[WARN] Group stratification unavailable', out.getvalue())
                self.check_disjoint(train, val)

    def test_invalid_labels_fail_not_fallback(self):
        for labels, pos in ((np.zeros(23), 0), (np.full(24, np.nan), 0), (np.zeros(24), 2)):
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                self.split(labels, pos=pos)


if __name__ == '__main__':
    unittest.main()
