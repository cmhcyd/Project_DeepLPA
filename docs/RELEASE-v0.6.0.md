# DeepLPA v0.6.0 - Weighted HEP analysis

The supervised JSON workflow accepts separate ROOT weight expressions for
training, validation, calibration and evaluation. Existing configurations
need no new fields. See the [configuration example](../README.md#event-weights-supervised-json).

## What changes for an analysis

- Train and validate with nonnegative weights. Select checkpoints by weighted
  background acceptance and lock a threshold at a target signal efficiency.
- Choose candidate or event statistics. With event keys, inference still
  exports every candidate; event selection uses the highest score. Candidate
  loss contributions can share one event weight.
- Compare several weight hypotheses at one frozen cut. The report includes
  event-clustered SumW2, effective counts, score histograms, weighted ROC/AUC
  and paired event bootstrap intervals. Grouped K-fold includes out-of-fold
  metrics. Signed weights are for yields and uncertainties, not probabilities.
- Check `weights.json` and `weights.png` against their manifest fingerprints.
  Model replay on unlabeled inputs requires neither weights nor event labels.

## Scope and checks

The optional significance is S/sqrt(S+B) with explicit preselection yields.
Bootstrap intervals condition on the trained models and locked thresholds.
DisCo penalties, preprocessing and batch normalization are not event-weighted.
This release does not change CWoLa sampling or add weighted DisCo scans.

Run from the project root in the project environment:

```sh
python -m unittest discover -s tests -v
python examples/supervised_wp_cpu_demo.py --weighted
```

The CPU demo uses synthetic ROOT inputs, two seeds and 128 unlabeled replay
rows from 64 events. The statistical tests include exact cumulative-weight
boundaries, integer expression overflow, signed cancellations within events,
tied-score ROC integration and direct resampling of entire event groups.
