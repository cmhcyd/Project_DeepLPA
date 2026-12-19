from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import uproot

from cwola import train_cwola, infer_cwola, validate_cwola_config
from cwola.data import BalancedMixtureBatchSampler
from examples.cwola_cpu_demo import fixture, PROJECT
from utils.decorrelation import disco_loss, compute_protected_bin_weights, ConditionalQuantileCalibrator


def comparison(base):
    config = fixture(base)
    rng = np.random.default_rng(22)
    n = 3200
    mass = rng.random(n)
    label = rng.random(n) < .12 + .76 * mass
    fields = {'run_id': np.ones(n, dtype=int), 'evt_id': np.arange(n),
              'selection': label.astype('i4'), 'observable': mass,
              'proxy': mass + rng.normal(0, .02, n), 'independent': .6 * label + rng.normal(size=n)}
    path = base/'sample.root'
    with uproot.recreate(path) as output:
        output.mktree('Tree1', fields)
    config['data'].update(train_files=[str(path)], eval_sets={})
    config['variables'] = dict(features=dict(scalar_branches=['proxy', 'independent']),
                               label_branches=['selection'], protected_branches=['observable'])
    config['selection'] = {f'mixture_{i}': {'expr': f'selection == {i}'} for i in (0, 1)}
    config['training'].update(epochs=6, batch_size=128, lr=.01)
    config['diagnostics'] = dict(enabled=False, bins=8, retention_quantiles=[.5])
    runs = {}
    for name in ('baseline', 'disco', 'reweight'):
        cfg = deepcopy(config)
        runs[name] = base/name
        cfg['output'] = dict(run_dir=str(runs[name]), output_root=str(base/f'{name}.root'))
        if name == 'baseline':
            cfg['calibration'].update(enabled=True, bins=8, min_bin_count=10)
        elif name == 'disco':
            cfg['decorrelation']['disco'].update({'enabled': True, 'lambda': 1., 'subset': 'per_mixture'})
        else:
            cfg['decorrelation']['reweight'].update(enabled=True, bins=8)
        train_cwola(cfg)
    subprocess.run([sys.executable, '-m', 'cwola.cli', 'compare', '--runs',
                    *[f'{name}:{path}' for name, path in runs.items()], '--out', str(base/'comparison')],
                   cwd=PROJECT, check=True, capture_output=True, text=True)
    return json.loads((base/'comparison/comparison_summary.json').read_text())['rows']


class Penalties(unittest.TestCase):
    def test_gradient(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(512, generator=g, requires_grad=True)
        y = torch.randn(512, 2, generator=g)
        self.assertLess(disco_loss(x, y).item(), .05)
        strong = disco_loss(x, torch.stack([x.detach(), x.detach() * 2], 1))
        self.assertGreater(strong.item(), .99)
        strong.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        terms = [disco_loss(x, y, max_samples=45, generator=torch.Generator().manual_seed(7)) for _ in range(2)]
        torch.testing.assert_close(*terms, rtol=0, atol=0)

    def test_degenerate(self):
        for n in (0, 3, 20):
            for x, y in [(torch.ones(n), torch.arange(n).float()), (torch.rand(n), torch.zeros(n))]:
                x.requires_grad_()
                loss = disco_loss(x, y)
                self.assertEqual(loss.item(), 0.)
                loss.backward()
                self.assertTrue((x.grad == 0).all())

    def test_weights_and_sampling(self):
        x = np.r_[np.zeros(10), np.ones(90), np.zeros(90), np.ones(10)]
        labels = np.arange(200) // 100
        for mode in ('match_mixture_0', 'uniform_within_mixture'):
            w, meta = compute_protected_bin_weights(np.column_stack((x, x)), labels, bins=2, mode=mode)
            self.assertEqual(len(meta['cells']), 2)
            self.assertTrue(np.all((w > 0) & (w <= 10)))
            for i in (0, 1):
                self.assertAlmostEqual(w[labels == i].mean(), 1.)
                self.assertAlmostEqual(np.average(x[labels == i], weights=w[labels == i]), .9 if mode == 'match_mixture_0' else .5)
            batches = [list(BalancedMixtureBatchSampler(labels, 16, seed=2, sample_weights=w)) for _ in range(2)]
            self.assertEqual(*batches)
            self.assertTrue(all(labels[b].sum() == 8 for b in batches[0]))
        w, _ = compute_protected_bin_weights(x, labels, bins=2, max_weight=2)
        self.assertAlmostEqual(w.max(), 2.)
        self.assertAlmostEqual(w.mean(), 1.)

    def test_fallback(self):
        mapper = ConditionalQuantileCalibrator(2, 3).fit([.1,.2,.3,.9], [0,0,0,1])
        scores, values = [.2,.2,.2], [0,1,np.nan]
        expected = mapper.transform(scores, values)
        np.testing.assert_allclose(expected, [2/3,.5,.5])
        self.assertEqual(mapper.fallback_count, 2)
        with TemporaryDirectory() as d:
            path = Path(d)/'model.npz'
            mapper.save(path)
            other = ConditionalQuantileCalibrator.load(path)
            np.testing.assert_array_equal(other.transform(scores, values), expected)


class Integration(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)

    def test_missing_protected(self):
        cfg = fixture(self.base)
        cfg['variables']['protected_branches'] = []
        for spec in [cfg['calibration'], *cfg['decorrelation'].values()]:
            spec['enabled'] = True
            cfg['decorrelation']['disco']['lambda'] = 1.
            with self.assertRaisesRegex(ValueError, 'protected_branches'):
                validate_cwola_config(cfg)
            spec['enabled'] = False

    def test_default_off_and_external(self):
        cfg = fixture(self.base)
        cfg['diagnostics']['enabled'] = False
        outputs = []
        for name in ['omitted', 'off', 'calibrated']:
            current = deepcopy(cfg)
            if name == 'omitted':
                del current['calibration'], current['decorrelation']
            elif name == 'calibrated':
                current['calibration'].update(enabled=True, min_bin_count=2)
            current['output'] = dict(run_dir=str(self.base/name), output_root=str(self.base/f'{name}.root'))
            train_cwola(current)
            with uproot.open(current['output']['output_root']) as root:
                tree = root['Tree1']
                self.assertEqual('cwola_score_cal' in tree.keys(), name == 'calibrated')
                outputs.append(tree['cwola_score'].array(library='np'))
                if name == 'calibrated':
                    ranks = tree['cwola_score_cal'].array(library='np')
                    self.assertEqual(ranks.dtype, np.float32)
                    self.assertTrue(((ranks >= 0) & (ranks <= 1)).all())
        for output in outputs[1:]: np.testing.assert_array_equal(output, outputs[0])
        run = self.base/'calibrated'
        with uproot.open(run/'eval_external.root') as root:
            self.assertIn('cwola_score_cal', root['Tree1'].keys())
        new = self.base/'unprotected.root'
        with uproot.open(cfg['data']['train_files'][0]) as source, uproot.recreate(new) as out:
            out.mktree('Tree1', source['Tree1'].arrays(['feat_0','tracks'], how=dict))
        with self.assertRaisesRegex(ValueError, 'protected'):
            infer_cwola(run, [new], self.base/'reject.root')

    def test_tradeoff_and_reference(self):
        rows = comparison(self.base)
        baseline, calibrated, disco, weighted = rows
        for row in (calibrated, disco, weighted):
            self.assertLess(row['jsd'], .55 * baseline['jsd'], rows)
        run = self.base/'baseline'
        with np.load(run/'splits.npz') as saved:
            for k in range(2):
                ref = (saved['cwola_fold'] != k) & (saved['mixture_id'] == 0)
                mapper = ConditionalQuantileCalibrator.load(run/f'fold_{k}/calibrator.npz')
                self.assertEqual(len(mapper.global_scores), int(ref.sum()))
        for path in ('classification_vs_sculpting.png', 'classification_vs_sculpting.pdf', 'comparison_table.csv'):
            self.assertGreater((self.base/'comparison'/path).stat().st_size, 100)
