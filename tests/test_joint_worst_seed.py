from pathlib import Path
import tempfile
import unittest

import numpy as np
import uproot

from utils.disco_scan import _seed_summary, run_scan
from utils.selection_comparison import compare_selections
from utils.supervised import lock_threshold


class JointWorstTests(unittest.TestCase):
    def test_joint_resampling_and_switching(self):
        labels = np.ones(8, dtype=int)
        base = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
        chosen = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=bool)
        a = np.arange(8) < 4
        regions = {'__all__': np.ones(8, dtype=bool), 'a': a, 'b': ~a}
        result = compare_selections(labels, base, chosen, 1, regions, bootstrap_reps=200, seed=12)
        self.assertEqual(result['worst']['baseline'], .5)
        self.assertEqual(result['worst']['selected'], .5)
        self.assertEqual(result['worst']['delta'], 0)
        rng = np.random.default_rng(12)
        expected = {key: [] for key in ('baseline', 'selected', 'delta')}
        winners = set()
        for _ in range(200):
            ix = rng.integers(8, size=8)
            local = [a[ix], ~a[ix]]
            if not all(mask.any() for mask in local):
                continue
            b = s = None
            if base[ix].any():
                b = max(abs(base[ix][mask].mean() / base[ix].mean() - 1) for mask in local)
                expected['baseline'].append(b)
            if chosen[ix].any():
                ss = [abs(chosen[ix][mask].mean() / chosen[ix].mean() - 1) for mask in local]
                winners.add(int(np.argmax(ss)))
                s = max(ss)
                expected['selected'].append(s)
            if b is not None and s is not None:
                expected['delta'].append(s-b)
        self.assertEqual(winners, {0, 1})
        for key, values in expected.items():
            got = result['worst']['bootstrap'][key]
            self.assertEqual(got['valid'], len(values))
            np.testing.assert_allclose(got['ci95'], np.quantile(values, [.025, .975]))
        same = compare_selections(labels, base, chosen, 1, regions, bootstrap_reps=200, seed=12)
        self.assertEqual(result, same)

    def test_empty_and_undefined(self):
        one = np.ones(2, dtype=bool)
        for regions in ({'__all__': one}, {'empty': ~one}):
            result = compare_selections([1, 1], one, one, 1, regions, bootstrap_reps=5, seed=1)
            self.assertIsNone(result['worst']['selected'])
            self.assertEqual(result['worst']['bootstrap']['delta'], {'ci95': None, 'valid': 0})

    def test_grouped_strata_joint_validity(self):
        groups = np.repeat(np.arange(4), 2)
        periods = np.repeat([0, 0, 1, 1], 2)
        region = np.tile([True, False], 4)
        baseline = np.array([1, 1, 1, 0, 0, 1, 1, 1], dtype=bool)
        selected = np.array([1, 0, 0, 1, 1, 1, 1, 0], dtype=bool)
        result = compare_selections(np.ones(8), baseline, selected, 1,
                                    {'a': region, 'b': ~region}, groups=groups,
                                    strata=periods, bootstrap_reps=100, seed=9)
        rng = np.random.default_rng(9)
        expected = [[] for _ in range(3)]
        for _ in range(100):
            ix = np.concatenate([np.flatnonzero(groups == i) for i in rng.integers(4, size=4)])
            for k, period in enumerate((None, 0, 1)):
                subset = ix if period is None else ix[periods[ix] == period]
                if not len(subset) or not baseline[subset].any() or not selected[subset].any():
                    continue
                masks = (region[subset], ~region[subset])
                if not all(mask.any() for mask in masks):
                    continue
                b = max(abs(baseline[subset][m].mean() / baseline[subset].mean() - 1) for m in masks)
                s = max(abs(selected[subset][m].mean() / selected[subset].mean() - 1) for m in masks)
                expected[k].append(s - b)
        actual = [result['worst']] + [row['worst'] for row in result['strata']]
        for row, values in zip(actual, expected):
            self.assertEqual(row['bootstrap']['delta']['valid'], len(values))
            np.testing.assert_allclose(row['bootstrap']['delta']['ci95'], np.quantile(values, [.025, .975]))

    def test_seed_statistics(self):
        entry = dict(threshold=.5, metrics=dict(auc=.75, signal_retention=.8, background_retention=.4),
                     worst_abs_R_minus_1=.2, regions={'r': {'R': 1.2, 'abs_R_minus_1': .2}},
                     ks={'z': {'statistic': .3}})
        single = _seed_summary([entry], ['r'], ['z'])
        self.assertEqual(single['metrics']['auc'], {'mean': .75, 'std': None, 'valid': 1})
        repeated = _seed_summary([entry, entry], ['r'], ['z'])
        self.assertEqual(repeated['metrics']['auc'], {'mean': .75, 'std': 0., 'valid': 2})

    def test_each_seed_has_own_validation_threshold(self):
        cfg = {'working_point': {'efficiency': .5}, 'pos_class': 1}
        labels = np.array([1, 1, 1, 1, 0])
        roles = np.full(5, 'validation')
        first = np.array([.1, .2, .8, .9, .4])
        second = np.array([.3, .4, .5, .6, .2])
        thresholds = [lock_threshold(cfg, score, labels, roles)['threshold'] for score in (first, second)]
        self.assertEqual(thresholds, [.8, .5])
        for score, threshold in zip((first, second), thresholds):
            self.assertEqual((score[labels == 1] >= threshold).sum(), 2)

    def test_scan_repeated_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, offset in [('train', 0), ('validation', 100)]:
                label = np.arange(24) % 2
                with uproot.recreate(root / f'{name}.root') as file:
                    file.mktree('Tree1', dict(label=label, feature=label + np.arange(24)/24.,
                                              event=np.arange(24)+offset, z=np.arange(24, dtype=float)))
            cfg = dict(training=dict(data=dict(train=[str(root/'train.root')], validation=[str(root/'validation.root')]),
                                     features=['derived_feature'], derived=[dict(name='derived_feature', expr='feature * 2')],
                                     target='label', pos_class=1, group_by=['event'], seeds=[3, 4],
                                     epochs=1, batch_size=12, disco=dict(protected=['z'])),
                       lambdas=[0], efficiency=.5, regions={'low': 'z < 12'}, bootstrap_reps=3)
            reports = []
            for name in ('first', 'second'):
                reports.append(run_scan(dict(cfg, run_dir=str(root/name)))['points'][0])
            self.assertEqual(reports[0]['seeds'], reports[1]['seeds'])
            self.assertEqual(reports[0]['seed_summary'], reports[1]['seed_summary'])
            self.assertEqual([x['seed'] for x in reports[0]['seeds']], [3, 4])
            self.assertEqual(reports[0]['seed_summary']['metrics']['auc']['valid'], 2)
            self.assertTrue((root/'first'/'scan_seeds.csv').is_file())
            from utils.supervised import predict_supervised_members, verify_supervised_run
            path = Path(reports[0]['run_dir'])
            with np.load(path/'splits.npz') as split, np.load(path/'predictions.npz') as saved:
                mask = split['role'] == 'validation'
                with uproot.open(root/'validation.root') as file:
                    features = file['Tree1']['feature'].array(library='np')[split['entry'][mask]]
                    z = file['Tree1']['z'].array(library='np')[split['entry'][mask]]
                probabilities = predict_supervised_members(path, {'feature': features})
                self.assertEqual(len(probabilities), len(verify_supervised_run(path)['members']))
                np.testing.assert_allclose(np.mean(probabilities, axis=0), saved['probabilities'][mask], rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(np.mean(probabilities, axis=0)[:, 1], saved['score'][mask], rtol=1e-6, atol=1e-7)
                labels = split['target'][mask]
                for entry, probability in zip(reports[0]['seeds'], probabilities):
                    score = probability[:, 1]
                    threshold = np.sort(score[labels == 1])[-6]
                    selected = score >= threshold
                    signal = labels == 1
                    r = selected[signal & (z < 12)].mean() / selected[signal].mean()
                    self.assertAlmostEqual(entry['threshold'], threshold)
                    self.assertAlmostEqual(entry['regions']['low']['R'], r)
                    self.assertAlmostEqual(entry['worst_abs_R_minus_1'], abs(r - 1))
                    self.assertAlmostEqual(entry['metrics']['signal_retention'], selected[signal].mean())
                    self.assertAlmostEqual(entry['metrics']['background_retention'], selected[~signal].mean())


if __name__ == '__main__':
    unittest.main()
