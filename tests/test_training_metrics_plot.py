import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ['MPLBACKEND'] = 'Agg'
import matplotlib.pyplot as plt
import numpy as np

from utils.plot import plot_training_metrics
from main import make_train_auc_loader
from torch.utils.data import DataLoader, TensorDataset, Subset, SequentialSampler
import torch


class TrainingMetricsPlotTests(unittest.TestCase):
    def plot(self, directory, **kwargs):
        plot_training_metrics([1, float('nan'), 0.5], [1.2, 0.9, 0.7],
                              [float('nan'), 0.8, 0.9], [0.4, 0.5, 0.6],
                              [0.7, 0.8, 0.9], [0.3, 0.2, 0.1],
                              [0.5, 0.4, 0.3], directory, **kwargs)
        for ext in ('png', 'pdf'):
            self.assertGreater((Path(directory or '.') / f'training_metrics.{ext}').stat().st_size, 0)

    def test_short_and_nan_with_legacy_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.plot(tmp)
            plot_training_metrics([1], [np.nan], [np.nan], [], [], [], [], tmp)
            self.assertGreater((Path(tmp) / 'training_metrics.pdf').stat().st_size, 0)
            for n in (1, 2, 140):
                with self.subTest(epochs=n), patch('utils.plot.plt.close') as close:
                    values = np.linspace(0, 1, n)
                    plot_training_metrics(values, values, values, values, values, values, values, tmp, best_epoch=1)
                    fig = close.call_args.args[0]
                    for ax in fig.axes[:3]:
                        ticks = ax.get_xticks()
                        np.testing.assert_array_equal(ticks, np.round(ticks))
                        self.assertLessEqual(len(ticks), 8)
                plt.close(fig)

    def test_roc_train_and_nan_gap(self):
        with tempfile.TemporaryDirectory() as tmp, patch('utils.plot.plt.close') as close:
            self.plot(tmp, train_aucs=[0.6, 0.7, 0.8], best_epoch=2,
                      val_roc=([0, 0.2, 1], [0, 0.8, 1], 0.8),
                      train_roc=([0, 0.1, 1], [0, 0.9, 1], 0.9), threshold_point=(0.2, 0.8))
            fig = close.call_args.args[0]
            axes = fig.axes
            self.assertEqual(len(axes), 4)
            for ax in (axes[0], axes[1], axes[2]):
                ticks = ax.get_xticks()
                np.testing.assert_array_equal(ticks, np.round(ticks))
                self.assertLessEqual(len(ticks), 8)
                self.assertTrue(any(line.get_linestyle() == '--' and np.array_equal(line.get_xdata(), [2, 2])
                                    for line in ax.lines))
            self.assertTrue(np.isnan(axes[0].lines[0].get_ydata()[1]))
            self.assertTrue(np.isnan(axes[0].lines[1].get_ydata()[1]))
            labels = [t.get_text() for t in axes[3].get_legend().get_texts()]
            self.assertIn('locked threshold', labels)
            self.assertIn('Validation ROC (AUC = 0.800)', labels)
            self.assertIn('Training ROC (optimistic) (AUC = 0.900)', labels)
            self.assertIn('Training AUC (optimistic)', [t.get_text() for t in axes[1].get_legend().get_texts()])
        plt.close(fig)

    def test_fixed_training_subset_sampling(self):
        data = TensorDataset(torch.arange(30))
        training = DataLoader(Subset(data, list(range(5, 25))), batch_size=4, shuffle=True)
        a = make_train_auc_loader(training, 7, 42, 4, 0)
        b = make_train_auc_loader(training, 7, 42, 4, 0)
        self.assertEqual(a.dataset.indices, b.dataset.indices)
        self.assertEqual(len(a.dataset), 7)
        self.assertIsInstance(a.sampler, SequentialSampler)
        self.assertTrue(set(a.dataset.indices) <= set(range(20)))
        self.assertEqual(len(make_train_auc_loader(training, 0, 42, 4, 0).dataset), 20)
        with self.assertRaises(ValueError):
            make_train_auc_loader(training, -1, 42, 4, 0)

    def test_current_directory_and_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                self.plot(None, val_roc=([0, 1], [0, 1], 0.5))
            finally:
                os.chdir(old)


if __name__ == '__main__':
    unittest.main()
