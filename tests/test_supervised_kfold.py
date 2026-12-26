import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import uproot

from utils.supervised import predict_supervised, verify_supervised_run
from utils.supervised_kfold import run_grouped_kfold


class GroupedKFoldTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = []
        for part in range(2):
            group = np.repeat(np.arange(30, dtype=np.int64), 2)
            label = np.tile(np.array([0, 1], dtype=np.int32), 30)
            path = self.root/f'part{part}.root'
            with uproot.recreate(path) as f:
                f['Tree1'] = dict(event=group + 2**55, period=np.ones(len(group), dtype=np.int32),
                                  label=label, x=group * 2. + label + part * .2,
                                  z=group * 3. + label, keep=(group != 0).astype(np.int32))
            self.files.append(str(path))
        self.config = dict(data=dict(train=self.files), features=['x'], target='label',
                           group_by=['period', 'event'], run_dir=str(self.root/'run'),
                           selection=dict(exclude='keep == 0'), epochs=1, batch_size=16,
                           audit=dict(group_by=['period']),
                           seeds=[2, 3], split_seed=7, val_ratio=.25,
                           working_point=dict(efficiency=.8),
                           disco=dict(protected=['z'], subset=1, mode='per_variable', **{'lambda': .1}))

    def test_replay_groups_preprocessing_and_exclusions(self):
        result = run_grouped_kfold(self.config, 3)
        run = Path(self.config['run_dir'])
        self.assertEqual(result['eligible_rows'], 116)
        self.assertEqual(result['excluded_rows'], 4)
        with np.load(run/'oof_predictions.npz') as data:
            oof = {key: data[key] for key in data.files}
        x = np.concatenate([uproot.open(path)['Tree1']['x'].array(library='np') for path in self.files])
        z = np.concatenate([uproot.open(path)['Tree1']['z'].array(library='np') for path in self.files])
        keys = np.repeat(np.arange(30), 2).tolist() * 2
        for group in range(1, 30):
            self.assertEqual(len(set(oof['fold'][np.array(keys) == group])), 1)
        self.assertTrue(np.all(oof['fold'][np.array(keys) == 0] == -1))
        self.assertTrue(np.all(oof['selected'][np.array(keys) == 0] == -1))
        for fold in range(3):
            folder = run/f'fold_{fold}'
            manifest = verify_supervised_run(folder)
            with np.load(folder/'splits.npz') as data:
                roles = data['role']
                self.assertEqual(int(data['group_event'].max()), 2**55 + 29)
            audit = json.loads((folder/'audit.json').read_text())
            self.assertEqual(audit['final_counts'], dict(Counter(roles.tolist())))
            self.assertEqual(manifest['counts'], audit['final_counts'])
            expected = Counter(zip(roles.tolist(), np.ones(len(roles), dtype=int).tolist(), oof['target'].tolist()))
            observed = {(row['role'], *row['values']): row['count'] for row in audit['final']}
            self.assertEqual(observed, expected)
            self.assertEqual(audit['scope_details']['final'], 'this fold')
            sets = [set(np.array(keys)[roles == role]) for role in ('train', 'validation', 'test')]
            self.assertTrue(all(not sets[i] & sets[j] for i in range(3) for j in range(i)))
            held = roles == 'test'
            np.testing.assert_allclose(predict_supervised(folder, {'x': x})[held], oof['probabilities'][held])
            with np.load(folder/'predictions.npz') as data:
                reference = data['score'][(roles == 'validation') & (oof['target'] == 1)]
                threshold = np.sort(reference)[-math.ceil(.8 * len(reference))]
                self.assertEqual(threshold, manifest['working_point']['threshold'])
                np.testing.assert_array_equal(oof['selected'][held], data['selected'][held])
            with np.load(folder/'scaler.npz') as scaler:
                np.testing.assert_allclose(scaler['mean'], [[x[roles == 'train'].mean()]])
            center = manifest['members'][0]['disco_groups'][0]['variables'][0]['center']
            self.assertAlmostEqual(center, z[(roles == 'train') & (oof['target'] == 1)].mean())
            np.testing.assert_array_equal(oof['selected'][held],
                                          oof['score'][held] >= manifest['working_point']['threshold'])
            np.testing.assert_array_equal(oof['selected'][held], oof['score'][held] >= oof['threshold'][held])

        # Extreme changes in one held-out fold must not change its fitted models or threshold.
        for part, path in enumerate(self.files):
            with uproot.open(path) as f:
                tree = f['Tree1']
                fields = {name: tree[name].array(library='np') for name in tree.keys()}
            held = oof['fold'][part*60:(part+1)*60] == 0
            fields['x'][held] += 1.e6
            fields['z'][held] -= 1.e6
            with uproot.recreate(path) as f:
                f['Tree1'] = fields
        first = json.loads((run/'fold_0'/'manifest.json').read_text())
        self.config['run_dir'] = str(self.root/'perturbed')
        run_grouped_kfold(self.config, 3)
        other = Path(self.config['run_dir'])/'fold_0'
        second = json.loads((other/'manifest.json').read_text())
        self.assertEqual(first['working_point'], second['working_point'])
        with np.load(run/'fold_0'/'scaler.npz') as a, np.load(other/'scaler.npz') as b:
            for name in a.files: np.testing.assert_array_equal(a[name], b[name])
        for member in first['members']:
            original = torch.load(run/'fold_0'/member['model'], weights_only=True)
            changed = torch.load(other/member['model'], weights_only=True)
            for name in original: torch.testing.assert_close(original[name], changed[name], rtol=0, atol=0)

    def test_reject_external_and_too_few_groups(self):
        self.config['data']['test'] = [self.files[0]]
        with self.assertRaisesRegex(ValueError, 'training inputs only'):
            run_grouped_kfold(self.config, 3)
        del self.config['data']['test']
        self.config['working_point']['files'] = [self.files[0]]
        with self.assertRaisesRegex(ValueError, 'external calibration'):
            run_grouped_kfold(self.config, 3)
        del self.config['working_point']['files']
        with self.assertRaisesRegex(ValueError, 'too few groups'):
            run_grouped_kfold(self.config, 40)

    def test_adaptive_encoding_is_train_only_and_replayable(self):
        self.config.update(profile_features=True,
                           encoding=dict(mode='standard_tree_ple', bins=4, min_samples_leaf=2),
                           model_selection=dict(metric='background_efficiency', efficiencies=[.5],
                                                region=dict(column='z', low=-1, high=100)))
        run_grouped_kfold(self.config, 3)
        run = Path(self.config['run_dir'])
        with np.load(run/'oof_predictions.npz') as data:
            fold = data['fold'].copy()
        with np.load(run/'fold_0'/'scaler.npz') as data:
            fitted = {key: data[key].copy() for key in data.files}
        original_manifest = json.loads((run/'fold_0'/'manifest.json').read_text())

        for part, path in enumerate(self.files):
            with uproot.open(path) as f:
                fields = {name: f['Tree1'][name].array(library='np') for name in f['Tree1'].keys()}
            held = fold[part*60:(part+1)*60] == 0
            fields['x'][held] += 1.e6
            with uproot.recreate(path) as f:
                f['Tree1'] = fields

        self.config['run_dir'] = str(self.root/'adaptive_perturbed')
        run_grouped_kfold(self.config, 3)
        other = Path(self.config['run_dir'])/'fold_0'
        with np.load(other/'scaler.npz') as data:
            for key, value in fitted.items():
                np.testing.assert_array_equal(data[key], value, err_msg=f'train-only state changed: {key}')
        manifest = json.loads((other/'manifest.json').read_text())
        self.assertEqual(manifest['working_point'], original_manifest['working_point'])
        self.assertEqual(manifest['feature_profile'], original_manifest['feature_profile'])
        self.assertEqual(manifest['feature_profile'][0]['valid'], manifest['counts']['train'])
        for member in manifest['members']:
            before = torch.load(run/'fold_0'/member['model'], map_location='cpu', weights_only=True)
            after = torch.load(other/member['model'], map_location='cpu', weights_only=True)
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        x = np.concatenate([uproot.open(path)['Tree1']['x'].array(library='np') for path in self.files])
        with np.load(Path(self.config['run_dir'])/'oof_predictions.npz') as data:
            held = data['fold'] == 0
            replay = predict_supervised(other, {'x': x})
            np.testing.assert_allclose(replay[held], data['probabilities'][held])

    def test_fixed_threshold_float_boundaries(self):
        run_grouped_kfold(self.config, 3)
        with np.load(Path(self.config['run_dir'])/'oof_predictions.npz') as data:
            row = np.flatnonzero(data['fold'] == 0)[0]
            score = float(data['score'][row])
        del self.config['working_point']
        limits = (np.nextafter(score, -np.inf), score, np.nextafter(score, np.inf),
                  float(np.nextafter(np.float32(score), np.float32(-np.inf))),
                  float(np.nextafter(np.float32(score), np.float32(np.inf))))
        x = np.concatenate([uproot.open(path)['Tree1']['x'].array(library='np') for path in self.files])
        for i, threshold in enumerate(limits):
            self.config.update(run_dir=str(self.root/f'boundary_{i}'), threshold=float(threshold))
            run_grouped_kfold(self.config, 3)
            run = Path(self.config['run_dir'])
            with np.load(run/'oof_predictions.npz') as data:
                eligible = data['fold'] >= 0
                self.assertEqual(data['selected'][row], int(i != 4))
                self.assertEqual(data['configured_threshold'][row], threshold)
                self.assertEqual(data['threshold'].dtype, data['score'].dtype)
                np.testing.assert_array_equal(data['selected'][eligible], data['score'][eligible] >= data['threshold'][eligible])
                self.assertTrue(np.all(data['selected'][~eligible] == -1))
                for fold in range(3):
                    held = data['fold'] == fold
                    with np.load(run/f'fold_{fold}'/'predictions.npz') as saved:
                        np.testing.assert_array_equal(data['selected'][held], saved['selected'][held])
                        np.testing.assert_array_equal(data['score'][held], saved['score'][held])
                    replay = predict_supervised(run/f'fold_{fold}', {'x': x})[:, 1]
                    np.testing.assert_array_equal(data['selected'][held], replay[held] >= float(threshold))
                    report = json.loads((run/'kfold_summary.json').read_text())['folds'][fold]['metrics']
                    self.assertEqual(report['selected_signal'], int(((data['target'] == 1) & held & (data['selected'] == 1)).sum()))
                    self.assertEqual(report['selected_background'], int(((data['target'] == 0) & held & (data['selected'] == 1)).sum()))


if __name__ == '__main__':
    unittest.main()
