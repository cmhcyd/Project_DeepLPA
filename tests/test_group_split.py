import sys
import tempfile
import unittest
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.group_split import split_event_groups


class GroupSplitTests(unittest.TestCase):
    def test_cross_file_exact_integer_keys_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.root" for i in range(2)]
            events = [[2**60, 2**60 + 1, 7, 8], [2**60, 2**60 + 1, 9, 10]]
            for path, evt in zip(paths, events):
                with uproot.recreate(path) as output:
                    output.mktree("Tree1", {"runno": np.ones(4, dtype=np.int64), "evtno": np.array(evt, dtype=np.int64)})
            train, val = split_event_groups(paths, "Tree1", "runno,evtno", 0.5, 42, 8)
            a, b = split_event_groups(paths, "Tree1", "runno,evtno", 0.5, 42, 8)
            np.testing.assert_array_equal(train, a)
            np.testing.assert_array_equal(val, b)
            keys = sum(events, [])
            self.assertFalse({keys[i] for i in train} & {keys[i] for i in val})
            self.assertEqual(sorted(np.r_[train, val].tolist()), list(range(8)))

    def test_reject_invalid_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.root"
            for values in (np.array([1., 2.]), np.array([[1, 2], [3, 4]]), ak.Array([[1], [2, 3]])):
                with uproot.recreate(path) as output:
                    output.mktree("Tree1", {"runno": values})
                with self.assertRaisesRegex(ValueError, "scalar integers"):
                    split_event_groups([path], "Tree1", "runno", 0.5, 42, 2)
            with self.assertRaisesRegex(ValueError, "Missing group"):
                split_event_groups([path], "Tree1", "missing", 0.5, 42, 2)
            with uproot.recreate(path) as output:
                output.mktree("Tree1", {"runno": np.array([1, 1])})
            with self.assertRaisesRegex(ValueError, "at least two"):
                split_event_groups([path], "Tree1", "runno", 0.5, 42, 2)
            with self.assertRaisesRegex(ValueError, "distinct, non-empty"):
                split_event_groups([path], "Tree1", "runno,", 0.5, 42, 2)


if __name__ == "__main__":
    unittest.main()
