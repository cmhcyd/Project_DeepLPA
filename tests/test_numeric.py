import io
import unittest

import numpy as np

from utils.preprocessing import (apply_encoding, apply_masked_scaler, fit_encoding,
                                 fit_masked_scaler, validate_encoding)


class NumericTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 2., np.nan, 1.], [1., 2., np.nan, 0.],
                           [2., 2., np.nan, 1.], [3., 2., np.nan, 0.],
                           [4., 2., np.nan, 1.], [5., 2., np.nan, 0.]])
        self.mask = np.isfinite(self.x)
        self.mask[1, 0] = False
        self.y = np.array([0, 0, 0, 1, 1, 1])

    def test_validate(self):
        self.assertEqual(validate_encoding({'mode': 'standard'})['bins'], 16)
        for spec in ({}, {'mode': 'x'}, {'mode': 'ple', 'bins': 1},
                     {'mode': 'ple', 'bins': True}, {'mode': 'ple', 'min_samples_leaf': 0},
                     {'mode': 'ple', 'append_valid_mask': 1}, {'mode': 'ple', 'bad': 1}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                validate_encoding(spec)

    def test_all_modes_roundtrip_and_train_only(self):
        for mode in ('standard', 'robust', 'quantile', 'ple', 'tree_ple',
                     'standard_ple', 'standard_tree_ple'):
            with self.subTest(mode=mode):
                spec = {'mode': mode, 'bins': 3, 'min_samples_leaf': 1, 'append_valid_mask': True}
                state = fit_encoding(self.x, self.mask, self.y, spec)
                self.assertTrue(all(v.dtype != object for v in state.values()))
                result = apply_encoding(self.x, self.mask, state)
                self.assertEqual(result.dtype, np.float32)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_array_equal(result[:, -4:], self.mask & (state['counts'] > 0))
                stream = io.BytesIO()
                np.savez(stream, **state)
                stream.seek(0)
                with np.load(stream, allow_pickle=False) as loaded:
                    np.testing.assert_array_equal(result, apply_encoding(self.x, self.mask, loaded))
                    heldout = np.array([[10000., 2., 9., 1.]])
                    np.testing.assert_array_equal(result, apply_encoding(self.x, self.mask, loaded))
                    self.assertTrue(np.isfinite(apply_encoding(heldout, np.ones_like(heldout, dtype=bool), loaded)).all())

    def test_standard_and_legacy(self):
        legacy = fit_masked_scaler(self.x, self.mask, append_valid_mask=True)
        expected = apply_masked_scaler(self.x, self.mask, legacy)
        np.testing.assert_array_equal(expected, apply_encoding(self.x, self.mask, legacy))
        state = fit_encoding(self.x, self.mask, self.y, {'mode': 'standard', 'append_valid_mask': True})
        np.testing.assert_array_equal(expected, apply_encoding(self.x, self.mask, state))
        stream = io.BytesIO()
        np.savez(stream, **legacy)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as loaded:
            np.testing.assert_array_equal(expected, apply_encoding(self.x, self.mask, loaded))

    def test_ple_values_and_tree_determinism(self):
        x = np.arange(5., dtype=float)[:, None]
        mask = np.ones_like(x, dtype=bool)
        state = fit_encoding(x, mask, [0, 0, 0, 1, 1], {'mode': 'ple', 'bins': 2})
        np.testing.assert_array_equal(apply_encoding(x, mask, state),
                                      [[0, 0], [.5, 0], [1, 0], [1, .5], [1, 1]])
        spec = {'mode': 'tree_ple', 'bins': 2, 'min_samples_leaf': 1}
        first = fit_encoding(x, mask, [0, 0, 0, 1, 1], spec)
        second = fit_encoding(x, mask, [0, 0, 0, 1, 1], spec)
        np.testing.assert_array_equal(first['nodes'], [0, 2.5, 4])
        np.testing.assert_array_equal(first['nodes'], second['nodes'])


if __name__ == '__main__':
    unittest.main()
