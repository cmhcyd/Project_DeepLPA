import json
import subprocess
import sys
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import awkward as ak
import numpy as np
import uproot

from cwola import infer_cwola, train_cwola, validate_cwola_config
from cwola.data import load_data, shuffle_group_labels
from cwola.diagnostics import ablate, diagnose_cwola
from examples.cwola_cpu_demo import fixture
from utils.physics_diagnostics import correlations, sculpting
from utils.preprocessing import fit_masked_scaler, apply_masked_scaler


class Diagnostics(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.cfg = fixture(self.base)
        self.run = self.base/'run'

    def test_figures_and_regions(self):
        self.cfg['diagnostics'].update(thresholds=[.45], retention_quantiles=[.5], reference_region='A')
        result = train_cwola(self.cfg)
        output = self.run/'diagnostics'
        report = json.loads((output/'diagnostics_summary.json').read_text())
        self.assertAlmostEqual(result['mixture_auc'], report['oof_auc'])
        self.assertEqual(len(report['roc']['folds']), 2)
        for row in report['roc']['folds']:
            for stats in row['classes'].values():
                self.assertTrue(0 <= stats['ks'] <= 1 and 0 <= stats['p_value'] <= 1)
                self.assertAlmostEqual(sum(stats['Held out']), 1.)
        self.assertEqual(set(report['regions']), {'A', 'B'})
        self.assertEqual(report['regions']['A']['n'], 16)
        self.assertTrue(.5 <= report['pairs'][0]['separation_auc'] <= 1)
        self.assertEqual(len(report['thresholds']), 2)
        self.assertTrue(report['warnings'])
        for stem in ('roc', 'sculpting_0', 'correlations', 'overtraining_0', 'overtraining_1'):
            for ext in ('png', 'pdf'):
                self.assertGreater((output/f'{stem}.{ext}').stat().st_size, 1000)

    def test_mass_sculpting(self):
        x = np.linspace(0, 1, 10000)
        independent = np.random.default_rng(7).permutation(x)
        biased = sculpting(x, x, [.7], 10)['cuts'][0]
        control = sculpting(x, independent, [.7], 10)['cuts'][0]
        for key in ('jsd', 'ks', 'max_relative_deviation'):
            self.assertGreater(biased[key], control[key] + .2)
        for lo, val, hi in zip(control['low'], control['retention'], control['high']):
            self.assertTrue(lo <= val <= hi)

    def test_detect_proxy(self):
        x = np.linspace(0, 1, 400)
        values = np.column_stack((np.random.default_rng(5).permutation(x), x.copy()))
        mask = np.ones_like(values, dtype=bool)
        mask[0, 1] = False
        values[0, 1] = 1e6
        rows = correlations(values, mask, ['independent', 'proxy'], {'target': x})
        self.assertTrue(rows[0]['warning'])
        self.assertFalse(rows[1]['warning'])
        self.assertEqual(rows[0]['n'], 399)
        for key in ('pearson', 'spearman', 'dcor'):
            self.assertAlmostEqual(rows[0][key], 1.)

    def test_derived_isolation(self):
        self.cfg['variables']['protected_branches'] = ['aux']
        for name in ('mass_a', 'aux'):
            self.cfg['variables']['features']['derived'] = [dict(name='proxy', expr='abs(tmp)'), dict(name='tmp', expr=f'{name} + 1')]
            with self.assertRaisesRegex(ValueError, 'overlap'):
                validate_cwola_config(self.cfg)
        self.cfg['variables']['features']['derived'] = [dict(name='proxy', expr='proxy + 2')]
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            validate_cwola_config(self.cfg)

    def test_scaler_missing_inputs(self):
        x = np.array([[0., 4.], [1., 4.], [8., np.inf], [np.nan, 33.]])
        mask = np.isfinite(x)
        for method, expected in [('median', 1.), ('mean', 3.)]:
            stats = fit_masked_scaler(x[:3], mask[:3], method, True)
            self.assertEqual(stats['fill'][0, 0], expected)
            self.assertEqual(stats['std'][0, 1], 1.)
            z = apply_masked_scaler(x, mask, stats)
            self.assertTrue(np.isfinite(z).all())
            self.assertEqual(z[2, 1], 0.)
            self.assertAlmostEqual(z[3, 0], (expected - 3.) / np.std([0., 1., 8.]))
            np.testing.assert_array_equal(z[:, 2:], mask)

    def test_median_is_not_mean_imputation(self):
        x = np.array([0., 0., 9., np.nan, np.inf, -999., 0.])[:, None]
        valid = np.arange(len(x))[:, None] < 3
        for method, expected in [('median', -3/np.sqrt(18)), ('mean', 0.)]:
            stats = fit_masked_scaler(x[:3], valid[:3], method)
            result = apply_masked_scaler(x, valid, stats)
            self.assertTrue(np.isfinite(result).all())
            np.testing.assert_allclose(result[3:], expected, atol=1e-7)
            del stats['fill_values']
            np.testing.assert_array_equal(apply_masked_scaler(x, valid, stats)[3:], 0.)

    def test_ordered_replay_identity(self):
        self.cfg['diagnostics']['enabled'] = False
        summary = train_cwola(self.cfg)
        self.assertAlmostEqual(diagnose_cwola(self.run, plots=False)['oof_auc'], summary['mixture_auc'])
        manifest = json.loads((self.run/'manifest.json').read_text())
        self.assertEqual(set(manifest['input_fingerprint']),
                         {'files', 'event_keys', 'features', 'valid_mask', 'protected', 'mixture_id'})
        path = self.cfg['data']['train_files'][0]
        with uproot.open(path) as source:
            arrays = source['Tree1'].arrays(library='ak', how=dict)
        with np.load(self.run/'splits.npz') as split:
            folds, y = split['cwola_fold'][:48], split['mixture_id'][:48]
        i, j = next((i, j) for i in range(48) for j in range(i+1, 48)
                    if y[i] == y[j] == 1 and folds[i] != folds[j])
        order = np.arange(48)
        order[i], order[j] = j, i
        np.testing.assert_array_equal(y[order], y)
        with uproot.recreate(path) as out:
            out.mktree('Tree1', {k: v[order] for k, v in arrays.items() if k != 'ntracks'})
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            diagnose_cwola(self.run)
        cli = subprocess.run([sys.executable, '-m', 'cwola.cli', 'diagnose', '--run_dir', str(self.run)],
                             capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        self.assertNotEqual(cli.returncode, 0)
        self.assertIn('ValueError: training input fingerprint mismatch', cli.stderr)

    def test_masked_root_and_independent_scalers(self):
        cfg = self.cfg
        cfg['diagnostics']['enabled'] = False
        cfg['data']['eval_sets'] = {}
        cfg['variables']['features'].update(missing_sentinels=[-999.], append_valid_mask=True,
                                           derived=[dict(name='positive', expr='abs(feat_0)')], impute='median')
        path = self.base/'missing.root'
        n = 96
        with uproot.recreate(path) as out:
            out.mktree('Tree1', {'run_id': np.zeros(n, dtype=int), 'evt_id': np.arange(n),
                                 'tracks': ak.Array([[0.] if i % 2 else [] for i in range(n)]),
                                 'feat_0': np.resize([np.nan, -999., np.inf, 1., 5., 2., 8.], n),
                                 'mass_a': np.resize([.3, 1.5], n), 'mass_b': np.ones(n)})
        cfg['data']['train_files'] = [str(path)]
        x, mask, _, _, _ = load_data([path], cfg)
        np.testing.assert_array_equal(mask[:, 1], np.arange(n) % 2 == 1)
        self.assertFalse(mask[:, 2].any())
        self.assertFalse(mask[:3, 0].any())
        np.testing.assert_array_equal(mask[:, 0], mask[:, 3])
        train_cwola(cfg)
        with np.load(self.run/'splits.npz') as splits:
            folds = splits['cwola_fold']
        expected = []
        for k in range(2):
            with np.load(self.run/f'fold_{k}/scaler.npz') as stats:
                training = x[(folds != k) & mask[:, 0], 0]
                self.assertAlmostEqual(stats['fill'][0, 0], np.median(training))
                self.assertAlmostEqual(stats['fill_values'][0, 0], np.median(training))
                expected.append((np.median(training) - training.astype(float).mean()) / training.astype(float).std())
                self.assertAlmostEqual(stats['mean'][0, 0], training.astype(float).mean())
        external = self.base/'external_missing.root'
        with uproot.recreate(external) as out:
            out.mktree('Tree1', {'feat_0': np.array([np.nan, -999., np.inf]), 'tracks': ak.Array([[0.], [], [3.]])})
        transformed = []
        def capture(values, valid, scaler):
            result = apply_masked_scaler(values, valid, scaler)
            transformed.append(result[:, 0])
            return result

        with patch('cwola.runner.apply_masked_scaler', side_effect=capture) as transform:
            infer_cwola(self.run, [external], self.base/'infer.root')
            self.assertEqual(transform.call_count, 2)
        self.assertTrue(any(abs(val) > .01 for val in expected))
        for column, value in zip(transformed, expected):
            np.testing.assert_allclose(column, value, atol=1e-7)
        with uproot.open(self.base/'infer.root') as output:
            self.assertTrue(np.isfinite(output['Tree1']['cwola_score'].array(library='np')).all())

    def test_group_shuffle(self):
        y = np.tile([1, 0, 0, 1, -1], 2)
        keys = [np.tile(np.arange(5), 2)]
        shuffled = shuffle_group_labels(y, keys, 9)
        np.testing.assert_array_equal(shuffled, shuffle_group_labels(y, keys, 9))
        np.testing.assert_array_equal(shuffled[:5], shuffled[5:])
        np.testing.assert_array_equal(shuffled == -1, y == -1)

    def test_null_control_and_ablation(self):
        path = self.base/'strong.root'
        rng = np.random.default_rng(41)
        n = 1200
        y = np.arange(n) % 2
        with uproot.recreate(path) as out:
            out.mktree('Tree1', {'run_id': np.ones(n, dtype=int), 'evt_id': np.arange(n),
                                 'strong': y + rng.normal(0, .1, n), 'noise': rng.normal(size=n),
                                 'mass_a': np.where(y, 1.5, .25), 'mass_b': np.ones(n)})
        cfg = self.cfg
        cfg['data'].update(train_files=[str(path)], eval_sets={})
        cfg['variables']['features'] = dict(scalar_branches=['strong', 'noise'])
        cfg['training'].update(epochs=5, lr=.01, batch_size=64)
        cfg['diagnostics'].update(enabled=False, retention_quantiles=[.5])
        cfg['controls']['ablation_groups'] = {'weak': ['strong']}
        report = ablate(cfg)
        baseline, reduced = report['rows']
        self.assertGreater(baseline['oof_auc'], .95)
        self.assertLess(reduced['delta_auc'], -.3)
        self.assertLess(reduced['delta_jsd']['mass_a'][0], -.1)
        self.assertTrue((self.run/'ablation/ablation_summary.csv').exists())
        cfg['output']['run_dir'] = str(self.base/'control')
        cfg['controls']['shuffle_mixture_labels'] = True
        control = train_cwola(cfg)['mixture_auc']
        self.assertLess(abs(control-.5), .1)
        self.assertLess(control, baseline['oof_auc']-.3)
        print(f"Synthetic OOF baseline {baseline['oof_auc']:.5f}, shuffled {control:.5f}, ablated {reduced['oof_auc']:.5f}")
