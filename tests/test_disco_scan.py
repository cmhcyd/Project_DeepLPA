import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import uproot

from utils.disco_scan import _pareto, run_scan
from utils.supervised import verify_supervised_run


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        for name, offset in [('train', 0), ('validation', 100)]:
            label = np.arange(40) % 2
            z1 = np.arange(40, dtype=float)
            z2 = np.arange(40, dtype=float)
            if name == 'validation':
                z1[1] = np.nan
                z2[3] = -999
                z2[5] = -999
            with uproot.recreate(self.base/f'{name}.root') as root:
                root.mktree('Tree1', dict(label=label, feature=label + np.arange(40)/40.,
                    event=np.arange(40)+offset, period=np.arange(40)%3, z1=z1, z2=z2))
        self.cfg = dict(training=dict(data=dict(train=[str(self.base/'train.root')], validation=[str(self.base/'validation.root')]),
            features=['feature'], target='label', group_by=['event'], seeds=[3, 4], epochs=1, batch_size=16,
            missing_sentinels=[-999], disco=dict(protected=['z1', 'z2'])),
            run_dir=str(self.base/'scan'), lambdas=[0, .1], efficiency=.8,
            regions={'low': 'z1 < 20'}, strata=['period'], bootstrap_reps=3)

    def fields(self, name):
        with uproot.open(self.base/f'{name}.root') as root:
            tree = root['Tree1']
            return {k: tree[k].array(library='np') for k in tree.keys()}

    def write_fields(self, name, fields):
        with uproot.recreate(self.base/f'{name}.root') as root:
            root.mktree('Tree1', fields)

    def test_scan_and_replay(self):
        result = run_scan(self.cfg)
        self.assertEqual([p['lambda_value'] for p in result['points']], [0, .1])
        for point in result['points']:
            self.assertEqual(len(verify_supervised_run(point['run_dir'])['members']), 2)
            self.assertEqual(point['ks']['z1']['before_count'], 19)
            self.assertEqual(point['ks']['z2']['before_count'], 18)
            self.assertEqual(len(point['strata']), 3)
            self.assertEqual(point['comparison']['bootstrap_reps'], 3)
            self.assertIn('__all__', point['comparison']['overall'])
        with (self.base/'scan'/'scan.json').open() as f:
            self.assertEqual(len(json.load(f)['points']), 2)
        self.assertTrue((self.base/'scan'/'scan.csv').is_file())

    def test_reject_blind_inputs_and_missing_validation_protected(self):
        self.cfg['training']['data']['test'] = ['never-read.root']
        with self.assertRaisesRegex(ValueError, 'forbids test'): run_scan(self.cfg)
        del self.cfg['training']['data']['test']
        self.cfg['training']['working_point'] = {'files': ['never-read.root'], 'efficiency': .8}
        with self.assertRaisesRegex(ValueError, 'forbids test'): run_scan(self.cfg)
        del self.cfg['training']['working_point']
        with uproot.open(self.base/'validation.root') as root:
            tree = root['Tree1']
            fields = {k: tree[k].array(library='np') for k in tree.keys() if k != 'z2'}
        with uproot.recreate(self.base/'validation.root') as root:
            root.mktree('Tree1', fields)
        self.cfg['lambdas'] = [0]
        with self.assertRaisesRegex(ValueError, 'missing scan column'): run_scan(self.cfg)
        self.assertFalse((self.base/'scan').exists())

    def test_undefined_is_not_pareto(self):
        points = [dict(metrics={'background_retention': .5}, worst_abs_R_minus_1=None),
                  dict(metrics={'background_retention': .4}, worst_abs_R_minus_1=.2),
                  dict(metrics={'background_retention': .5}, worst_abs_R_minus_1=.3)]
        _pareto(points)
        self.assertEqual([p['pareto'] for p in points], [None, True, False])

    def test_no_regions_keeps_paired_global(self):
        self.cfg['regions'] = {}
        self.cfg['lambdas'] = [0]
        point = run_scan(self.cfg)['points'][0]
        self.assertIsNone(point['pareto'])
        self.assertIn('__all__', point['comparison']['overall'])
        self.assertEqual(point['comparison']['group_count'], 40)

    def test_cli(self):
        self.cfg['lambdas'] = [0]
        path = self.base/'config.json'
        path.write_text(json.dumps(self.cfg))
        subprocess.run([sys.executable, '-B', '-m', 'utils.disco_scan', '--config', str(path)],
                       cwd=Path(__file__).resolve().parents[1],
                       env=dict(os.environ, OMP_NUM_THREADS='1', MPLBACKEND='Agg'), check=True)
        self.assertTrue((self.base/'scan'/'scan.json').is_file())

    def test_validation_only_observers_and_large_integer_periods(self):
        train, validation = self.fields('train'), self.fields('validation')
        train['period'] = np.full(40, 2**53, dtype=np.int64)
        validation['period'] = np.array([2**53 + (i % 4 // 2) for i in range(40)], dtype=np.uint64)
        validation['observer'] = np.arange(40, dtype=np.int32)
        validation['phase'] = np.full(40, 7, dtype=np.int32)
        self.write_fields('train', train)
        self.write_fields('validation', {k: v[:20] for k, v in validation.items()})
        self.write_fields('validation2', {k: v[20:] for k, v in validation.items()})
        self.cfg['training']['data']['validation'].append(str(self.base/'validation2.root'))
        self.cfg['training']['selection'] = {'common': 'feature >= 0.5', 'exclude': 'feature > 1.8'}
        self.cfg['regions'] = {'high': 'period == 9007199254740993', 'first_half': 'observer < 20'}
        self.cfg['strata'] = ['period', 'phase']
        self.cfg['lambdas'] = [0]
        point = run_scan(self.cfg)['points'][0]
        periods = {tuple(x['value']) for x in point['strata']}
        self.assertEqual(periods, {(2**53, 7), (2**53 + 1, 7)})
        active = validation['feature'] >= .5
        signal = validation['label'] == 1
        counts = point['comparison']['overall']
        self.assertEqual(counts['__all__']['counts']['global']['signal']['denominator'], int((active & signal).sum()))
        self.assertEqual(counts['high']['counts']['local']['signal']['denominator'], int((active & signal & (validation['period'] == 2**53 + 1)).sum()))
        self.assertEqual(counts['first_half']['counts']['local']['signal']['denominator'], int((active & signal & (validation['observer'] < 20)).sum()))

    def test_mixed_validation_integer_dtypes_are_rejected(self):
        validation = self.fields('validation')
        validation['period'] = (np.arange(40, dtype=np.uint64) % 2) + 2**53
        self.write_fields('validation', {k: v[:20] for k, v in validation.items()})
        second = {k: v[20:] for k, v in validation.items()}
        second['period'] = second['period'].astype(np.int64)
        self.write_fields('validation2', second)
        self.cfg['training']['data']['validation'].append(str(self.base/'validation2.root'))
        self.cfg['lambdas'] = [0]
        with self.assertRaisesRegex(ValueError, 'incompatible integer types for scan column period'):
            run_scan(self.cfg)
        self.assertFalse((self.base/'scan').exists())

    def test_nonzero_lambda_requires_training_protected(self):
        train = self.fields('train')
        del train['z2']
        self.write_fields('train', train)
        with self.assertRaisesRegex(ValueError, 'missing column z2'):
            run_scan(self.cfg)

    def test_internal_split_multifile_filter_alignment(self):
        source = self.fields('train')
        self.write_fields('train', {k: v[:20] for k, v in source.items()})
        self.write_fields('train2', {k: v[20:] for k, v in source.items()})
        self.cfg['training']['data'] = {'train': [str(self.base/'train.root'), str(self.base/'train2.root')]}
        self.cfg['training']['selection'] = {'common': 'feature >= 0.25', 'exclude': 'feature > 1.8'}
        self.cfg['training']['val_ratio'] = .4
        self.cfg['regions'] = {'low': 'z1 < 20'}
        self.cfg['lambdas'] = [0]
        point = run_scan(self.cfg)['points'][0]
        with np.load(Path(point['run_dir'])/'splits.npz') as split:
            mask = split['role'] == 'validation'
            idx = split['file_id'][mask] * 20 + split['entry'][mask]
            self.assertTrue((source['feature'][idx] >= .25).all())
            self.assertTrue((source['feature'][idx] <= 1.8).all())
            signal = source['label'][idx] == 1
            summary = point['comparison']['overall']['low']['counts']
            self.assertEqual(summary['global']['signal']['denominator'], int(signal.sum()))
            self.assertEqual(summary['local']['signal']['denominator'], int((signal & (source['z1'][idx] < 20)).sum()))
            self.assertEqual({tuple(x['value']) for x in point['strata']}, {(int(x),) for x in source['period'][idx]})


if __name__ == '__main__':
    unittest.main()
