import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cwola import validate_cwola_config
from cwola.data import BalancedMixtureBatchSampler, load_data
from examples.cwola_cpu_demo import fixture
from utils.expressions import (evaluate_expression, evaluate_selection,
                               extract_expression_variables, validate_branch_roles)
from utils.group_split import split_event_group_kfold


class Selections(unittest.TestCase):
    def test_expressions(self):
        x = np.array([1., 2., 3.])
        expr = 'hypot(x, y) + atan2(y, x) + clip(-x, -1, 1)'
        self.assertEqual(extract_expression_variables(expr), {'x', 'y'})
        np.testing.assert_allclose(evaluate_expression(expr, {'x': x, 'y': x}),
                                   np.hypot(x, x) + np.pi / 4 - 1)
        np.testing.assert_array_equal(evaluate_selection({'expr': '(0 < x <= 2) & ~(x == 1)'}, {'x': x}),
                                      [False, True, False])

    def test_unsafe_expressions(self):
        x = np.array([4.])
        for expr in ('__import__("os")', 'x[0]', 'x.dtype', 'open(x)', 'abs(x,x)',
                     'clip(x,1,2,x)', 'log(x,out=x)', 'lambda: 2', '[i for i in x]', 'x and x'):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                evaluate_expression(expr, {'x': x})
        self.assertEqual(x[0], 4)

    def test_interval_boundaries(self):
        for closed, edges in [('left', [1, 0]), ('right', [0, 1]), ('both', [1, 1]), ('neither', [0, 0])]:
            spec = {'window': {'var': 'x', 'range': [1, 2], 'closed': closed}}
            np.testing.assert_array_equal(evaluate_selection(spec, {'x': [1, 2]}), edges)
        for spec in ({'box': {}}, {'window': {'var': 'x', 'range': [2, 1]}},
                     {'sidebands': {'var': 'x', 'ranges': []}}, {'any': []}):
            with self.assertRaises(ValueError):
                evaluate_selection(spec, {'x': [1, 2]})

    def test_missing_and_nonfinite(self):
        spec = {'not': {'any': [{'expr': 'x < 0'}, {'expr': 'y < 0'}]}}
        np.testing.assert_array_equal(evaluate_selection(spec, {'x': [0, np.nan, np.inf, 2], 'y': [1, 1, 1, -1]}),
                                      [True, False, False, False])
        with self.assertRaises(ValueError):
            evaluate_selection(spec, {'x': [0]})

    def test_roles(self):
        validate_branch_roles(['x'], ['mass'], ['mass'], ['x'])
        validate_branch_roles(['x'], [], [], [])
        for label, protected in [(['x'], []), ([], ['x'])]:
            with self.assertRaises(ValueError):
                validate_branch_roles(['x'], label, protected, [])

    def test_batch_sampling(self):
        y = np.array([0] * 24 + [1] * 9)
        for mode in ('balanced', 'stratified'):
            def batches():
                return list(BalancedMixtureBatchSampler(y, 8, mode, seed=9))
            seq = batches()
            self.assertEqual(seq, batches())
            self.assertEqual(set(sum(seq, [])), set(range(len(y))))
            for batch in seq:
                self.assertLessEqual(len(batch), 8)
                self.assertEqual(set(y[batch]), {0, 1})
                if mode == 'balanced':
                    self.assertEqual(y[batch].sum(), 4)
            if mode == 'stratified':
                self.assertEqual(len(sum(seq, [])), len(y))
        for batch in BalancedMixtureBatchSampler([0] * 25 + [1], 8, 'stratified', min_per_mixture=2):
            self.assertGreaterEqual(batch.count(25), 2)
        for labels, size in [([0], 2), ([0, 1], 3), ([0, -1, 1], 4)]:
            with self.assertRaises(ValueError):
                BalancedMixtureBatchSampler(labels, size)


class GroupedData(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cfg = fixture(self.base)
        self.files = self.cfg['data']['train_files']

    def test_strict_config(self):
        for part, key, value in [('training', 'lr', np.nan), ('training', 'seed', True),
                                 ('training', 'sampling', 'invalid'), ('split', 'n_folds', 1),
                                 ('variables', 'protected_branches', ['tracks']),
                                 ('variables', 'label_branches', ['feat_0']), ('data', 'per_file', 1),
                                 ('model', 'model_class', 'os.system')]:
            cfg = validate_cwola_config(self.cfg)
            cfg[part][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_cwola_config(cfg)
        with self.assertRaises(ValueError):
            validate_cwola_config(dict(self.cfg, unknown=True))

    def test_overlap(self):
        self.cfg['selection']['mixture_0'] = self.cfg['selection']['mixture_1']
        with self.assertRaisesRegex(ValueError, 'overlap'):
            load_data(self.files, self.cfg)

    def test_lengths_and_mask(self):
        self.cfg['variables']['observer_branches'] = ['run_id']
        metadata = {}
        x, mask, _, counts, names = load_data(self.files, self.cfg, metadata=metadata)
        self.assertEqual(counts, [48, 48])
        self.assertEqual(names, ['feat_0', 'tracks_0', 'tracks_1'])
        self.assertEqual(x.shape, mask.shape)
        np.testing.assert_array_equal(metadata['lengths']['tracks'], np.arange(96) % 4)
        np.testing.assert_array_equal(mask[:, 1:].sum(1), np.minimum(np.arange(96) % 4, 2))
        self.assertEqual(len(metadata['observations']['run_id']), 96)

    def test_groups_and_active_mask(self):
        y = load_data(self.files, self.cfg)[2]
        args = (self.files, 'Tree1', ['run_id', 'evt_id'], 3, 9, 96, y, y >= 0)
        folds = split_event_group_kfold(*args)
        self.assertEqual(folds.dtype, np.int32)
        np.testing.assert_array_equal(folds, split_event_group_kfold(*args))
        np.testing.assert_array_equal(folds == -1, y == -1)
        np.testing.assert_array_equal(folds[24:48], folds[48:72])
        for k in range(3):
            self.assertEqual(set(y[folds == k]), {0, 1})
            self.assertEqual(set(y[(folds != k) & (y >= 0)]), {0, 1})

    def test_bad_keys_and_groups(self):
        for key in ('feat_0', 'tracks', 'missing'):
            with self.assertRaises(ValueError):
                split_event_group_kfold(self.files, 'Tree1', [key], 2, 0, 96, np.arange(96) % 2)
        for labels in (np.zeros(96), np.arange(96) == 1):
            with self.assertRaises(ValueError):
                split_event_group_kfold(self.files, 'Tree1', ['evt_id'], 2, 0, 96, labels)
        with self.assertRaises(ValueError):
            split_event_group_kfold(self.files, 'Tree1', ['evt_id'], 1, 0, 96, np.arange(96) % 2)
