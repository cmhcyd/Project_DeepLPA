import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import awkward as ak
import numpy as np
import torch
import uproot

from cwola import train_cwola, infer_cwola
from cwola.data import load_data
from examples.cwola_cpu_demo import fixture, sample
from model.MLP import MLP
from utils.saveroot import save_extra_branches_root


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.cfg = fixture(self.base)
        self.files = self.cfg['data']['train_files']
        self.run = self.base/'run'

    def test_ordered_root(self):
        extra = {'row': np.arange(96, dtype=np.int32)}
        for per_file in (False, True):
            results = save_extra_branches_root(self.base/'merged.root', 'Tree1', self.files,
                                               [48, 48], extra, ['tracks', 'evt_id'], ['meta'], per_file)
            outputs = results if per_file else [results]
            for i, path in enumerate(outputs):
                with uproot.open(path) as root:
                    tree = root['Tree1']
                    self.assertEqual(tree.classname, 'TTree')
                    self.assertNotIn('feat_0', tree.keys())
                    expected = [i * 24] if per_file else [0, 24]
                    np.testing.assert_array_equal(root['meta']['offset'].array(library='np'), expected)
                    np.testing.assert_array_equal(tree['row'].array(library='np'), np.arange(tree.num_entries) + i * 48)
                    tracks = tree['tracks'].array()
                    np.testing.assert_array_equal(ak.num(tracks), np.arange(len(tracks)) % 4)

    def test_reject_bad_writes(self):
        for extra, counts in [({'x': np.zeros(95)}, [48, 48]), ({'evt_id': np.zeros(96)}, [48, 48]),
                              ({'x': np.zeros(96)}, [47, 49])]:
            with self.assertRaises(ValueError):
                save_extra_branches_root(self.base/'invalid.root', 'Tree1', self.files, counts, extra)
        self.assertFalse((self.base/'invalid.root').exists())

    def test_oof_scalers_and_independent_inference(self):
        self.cfg['variables']['features']['scalar_branches'].append('run_id')
        self.cfg['training']['sampling'] = 'stratified'
        result = train_cwola(self.cfg)
        self.assertEqual(result['rows'], 96)
        manifest = json.loads((self.run/'manifest.json').read_text())
        self.assertEqual(manifest['score_disclaimer'], 'cwola_score is a mixture discriminant and must not be interpreted as a physical signal probability')
        x, _, y, counts, names = load_data(self.files, self.cfg)
        self.assertEqual(manifest['feature_names'], names)
        with np.load(self.run/'splits.npz') as saved:
            np.testing.assert_array_equal(saved['file_event_counts'], counts)
            np.testing.assert_array_equal(saved['mixture_id'], y)
            folds = saved['cwola_fold']
        with uproot.open(result['output']) as root:
            tree = root['Tree1']
            np.testing.assert_array_equal(tree['cwola_fold'].array(library='np'), folds)
            np.testing.assert_array_equal(tree['mixture_id'].array(library='np'), y)
            score = tree['cwola_score'].array(library='np')
            self.assertFalse({'pred_prob_1', 'pred_class'} & set(tree.keys()))
        deployment = self.base/'deployment'
        deployment.mkdir()
        shutil.copy(self.run/'manifest.json', deployment)
        independent = sample(self.base/'no_selection.root', 100, selected=False)
        new = load_data([independent], self.cfg, selection_optional=True)[0]
        all_probs, ext_logits = [], []
        for k in range(2):
            folder = self.run/f'fold_{k}'
            (deployment/folder.name).mkdir()
            for name in ('model.pt', 'scaler.npz'):
                shutil.copy(folder/name, deployment/folder.name)
            self.assertTrue(json.loads((folder/'history.json').read_text()))
            training = x[(y >= 0) & (folds != k)]
            mean = training.mean(axis=0, keepdims=True)
            std = training.std(axis=0, keepdims=True)
            std[std == 0] = 1
            with np.load(folder/'scaler.npz') as params:
                np.testing.assert_allclose(params['mean'], mean)
                np.testing.assert_allclose(params['std'], std)
            model = MLP(x.shape[1], 8, 2, dropout=0)
            model.load_state_dict(torch.load(folder/'model.pt', map_location='cpu', weights_only=True))
            model.eval()
            with torch.no_grad():
                prediction = model(torch.from_numpy((x - mean) / std)).softmax(1)[:, 1].numpy()
                ext_logits.append(model(torch.from_numpy((new - mean) / std)))
            all_probs.append(prediction)
            np.testing.assert_allclose(score[folds == k], prediction[folds == k], atol=1e-6)
        np.testing.assert_allclose(score[y < 0], np.mean(all_probs, axis=0)[y < 0], atol=1e-6)
        for mode in ('mean_score', 'mean_logit'):
            manifest['config']['training']['ensemble_mode'] = mode
            (deployment/'manifest.json').write_text(json.dumps(manifest))
            summary = infer_cwola(deployment, [independent], self.base/f'{mode}.root')
            self.assertIsNone(summary['mixture_auc'])
            logits = torch.stack(ext_logits)
            expected = logits.softmax(2).mean(0) if mode == 'mean_score' else logits.mean(0).softmax(1)
            with uproot.open(summary['output']) as root:
                tree = root['Tree1']
                np.testing.assert_allclose(tree['cwola_score'].array(library='np'), expected[:, 1], atol=1e-6)
                for key in ('mixture_id', 'cwola_fold'):
                    self.assertTrue(np.all(tree[key].array(library='np') == -1))
        self.assertIsNotNone(json.loads((self.run/'eval_external.json').read_text())['mixture_auc'])
