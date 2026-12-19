"""Synthetic offline rendering checks; run directly for reproducible example figures."""
import json
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.axes import Axes

from utils.scan_plots import plot_scan


REPORT = {'points': [
    {'lambda_value': 0, 'metrics': {'background_retention': .38}, 'worst_abs_R_minus_1': .30, 'pareto': False,
     'ks': {'mass_long_protected_variable_name_for_a_candidate': {'statistic': .16, 'before_count': 1000, 'after_count': 741},
            'momentum': {'statistic': .05, 'before_count': 990, 'after_count': 730}}},
    {'lambda_value': .5, 'metrics': {'background_retention': .38}, 'worst_abs_R_minus_1': .30, 'pareto': False,
     'ks': {'mass_long_protected_variable_name_for_a_candidate': {'statistic': .10, 'before_count': 1000, 'after_count': 740},
            'momentum': {'statistic': None, 'before_count': 990, 'after_count': 0}}},
    {'lambda_value': 1, 'metrics': {'background_retention': .43}, 'worst_abs_R_minus_1': .12, 'pareto': True,
     'comparison': {'worst': {'bootstrap': {'selected': {'ci95': [.15, .21], 'valid': 100}}}},
     'ks': {'mass_long_protected_variable_name_for_a_candidate': {'statistic': .04, 'before_count': 1000, 'after_count': 739}}},
    {'lambda_value': 2, 'metrics': {'background_retention': .44}, 'worst_abs_R_minus_1': .121, 'pareto': False,
     'ks': {'momentum': {'statistic': .02, 'before_count': 990, 'after_count': 728}}},
    {'lambda_value': 3, 'metrics': {'background_retention': None}, 'worst_abs_R_minus_1': None, 'pareto': None, 'ks': {}}
]}


class ScanPlotsTest(unittest.TestCase):
    def test_frontier_baseline_and_edge_label(self):
        report = deepcopy(REPORT)
        report['points'][0]['pareto'] = True
        scattered, annotations = [], {}
        scatter, annotate = Axes.scatter, Axes.annotate

        def capture_scatter(ax, *args, **kwargs):
            scattered.append(kwargs)
            return scatter(ax, *args, **kwargs)

        def capture_annotate(ax, text, *args, **kwargs):
            annotations[text] = kwargs['xytext']
            return annotate(ax, text, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Axes, 'scatter', capture_scatter), patch.object(Axes, 'annotate', capture_annotate):
            plot_scan(report, tmp)
        self.assertEqual(scattered[0]['marker'], 'D')
        self.assertEqual(scattered[0]['facecolors'], '#b5472e')
        self.assertGreater(annotations['3'][1], 0)

    def test_selected_interval_is_not_forced_to_include_estimate(self):
        calls = []
        original = Axes.vlines

        def capture(ax, x, lower, upper, *args, **kwargs):
            calls.append((x, lower, upper))
            return original(ax, x, lower, upper, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Axes, 'vlines', capture):
            plot_scan(REPORT, tmp)
        self.assertEqual(calls, [(.43, .15, .21)])

    def test_offline_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            json_path = directory / 'scan.json'
            json_path.write_text(json.dumps(REPORT))
            subprocess.run([sys.executable, '-B', '-m', 'utils.scan_plots', str(json_path), str(directory / 'plots')], check=True)
            files = plot_scan({'points': []}, directory / 'empty')
            for file in files:
                self.assertGreater(file.stat().st_size, 1000)
            for name in ('pareto.png', 'pareto.pdf', 'ks_by_variable.png', 'ks_by_variable.pdf'):
                self.assertGreater((directory / 'plots' / name).stat().st_size, 1000)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--example':
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        (out / 'scan.json').write_text(json.dumps(REPORT, indent=2))
        plot_scan(REPORT, out)
    else:
        unittest.main()
