import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

from utils.evaluation_report import _figure, write_report


def row(selection, *, signed=False, kind='model', sample='s'):
    return dict(sample=sample, region='r', weight='w', selection=selection, kind=kind,
                threshold=.5 if kind == 'model' else None, signal_before=10.,
                background_before=20., signal_after=5., background_after=4.,
                signal_sumw2=9., background_sumw2=16., signal_efficiency=.5,
                background_efficiency=.2, purity=5/9, auc=.8, signed=signed,
                extra_scalar='retained')


class ReportTests(unittest.TestCase):
    def report(self):
        return {'config': {'nested': [1, None]}, 'working_points': {'net': {
            'objective': 'purity', 'threshold': .5, 'scan': {
                'threshold': [.3, .5], 'signal_efficiency': [.8, .5],
                'background_efficiency': [.4, .2], 'value': [.6, .7]}}},
            'rows': [row('signed', signed=True, sample='signed'), row('baseline', kind='cut'),
                     row('net')],
            'details': [{'roc': None}, {'roc': None},
                        {'roc': {'fpr': [0., .2, 1.], 'tpr': [0., .5, 1.],
                                 'thresholds': [1., .5, 0.]}, 'bootstrap': None}],
            'extra': {'kept': True}}

    def test_outputs_and_preview(self):
        report = self.report()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch('utils.evaluation_report._figure', wraps=_figure) as figure:
                write_report(path, report)
            self.assertEqual(json.loads((path / 'report.json').read_text()), report)
            with (path / 'cutflow.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2]['extra_scalar'], 'retained')
            with (path / 'scan.csv').open(newline='') as stream:
                scan = list(csv.DictReader(stream))
            self.assertEqual([(r['model'], r['threshold']) for r in scan], [('net', '0.3'), ('net', '0.5')])
            self.assertEqual(len(figure.call_args_list), 2)
            self.assertEqual(figure.call_args_list[1].args[0], ('s', 'r', 'w'))
            pdf = (path / 'report.pdf').read_bytes()
            self.assertTrue(pdf.startswith(b'%PDF'))
            self.assertIn(b'/Count 2', pdf)
            self.assertTrue((path / 'report.png').read_bytes().startswith(b'\x89PNG'))

    def test_signed_suppresses_probabilities(self):
        signed = row('signed', signed=True)
        fig = _figure(('s', 'r', 'w'), [(signed, {'roc': {'fpr': [0, 1], 'tpr': [0, 1]}})])
        self.assertEqual(len(fig.axes[0].lines), 0)
        self.assertEqual(len(fig.axes[0].collections), 0)
        self.assertNotIn('AUC', [cell.get_text().get_text() for cell in fig.axes[1].tables[0].get_celld().values()])
        plt.close(fig)

    def test_many_long_labels_and_empty(self):
        report = self.report()
        report['rows'] = [row('long selection name ' * 4 + str(i)) for i in range(25)]
        report['details'] = [{'roc': None} for _ in report['rows']]
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), report)
            self.assertTrue((Path(tmp) / 'report.png').stat().st_size)
        report['rows'], report['details'] = [], []
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), report)
            self.assertTrue((Path(tmp) / 'report.pdf').stat().st_size)

    def test_reject_nonfinite_json_and_misalignment(self):
        report = self.report()
        with tempfile.TemporaryDirectory() as tmp:
            report['extra'] = float('nan')
            with self.assertRaises(ValueError):
                write_report(Path(tmp), report)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            report['extra'] = None
            report['details'].pop()
            with self.assertRaises(ValueError):
                write_report(Path(tmp), report)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
