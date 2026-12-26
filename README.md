# Project_DeepLPA

An open-source software toolkit designed for event-level deep learning analysis
of high-energy physics data stored in the ROOT format.

## Installation

Use Python 3.11 or newer for the JSON workflows below (their file fingerprints
use `hashlib.file_digest`). The original training CLI supports Python 3.9+.
Choose a PyTorch build for your CPU/CUDA environment and install the base dependencies:

```bash
python -m pip install -r requirements.txt
```

For Optuna search, pruning, interactive plots, and journal-file persistence:

```bash
python -m pip install -r requirements-hpo.txt
```

Uproot reads/writes ROOT files without requiring a C++ ROOT installation.
The writer explicitly produces TTrees, including when using Uproot 5.7+.
Models and losses are selected by their Python class paths and JSON arguments.

## Standalone physics evaluation

Compare precomputed ROOT scores with traditional cuts without a checkpoint,
training directory or PyTorch. Use Python 3.11+ with NumPy, Uproot,
scikit-learn and Matplotlib. The demo generates separate development and
evaluation trees, locks two thresholds and writes a complete report:

```bash
python examples/evaluate_cpu_demo.py demo-evaluation
```

For your own data, use `python -m utils.evaluate --config evaluation.json`.
Run `python examples/dalitz_probe_demo.py demo-dalitz` to detect a joint
selection pattern invisible in both one-dimensional projections using a
group-cross-fitted pass/fail classifier on mass-squared coordinates.
See the [evaluation guide](docs/EVALUATION.md) for the input contract,
operating points and statistical conventions.

## Supervised and CWoLa workflows

Run either CPU demo from the project root without supplying data:

```bash
python examples/supervised_wp_cpu_demo.py
python examples/cwola_cpu_demo.py
```

Run `python examples/supervised_wp_cpu_demo.py --weighted --physics --workdir demo-physics`
to combine supervised classification, DisCo and a registered physics objective.
The example checks the loss decomposition and replays a two-seed ensemble
on an unlabeled ROOT tree containing only the two raw features. See the
[physics loss contract](docs/STRATEGY_CONTRACT.md#additive-supervised-physics-losses).

For your own ROOT files, edit the input paths, branch names and output paths in
the examples. Use a new run directory and trusted configs and model artifacts.

**Supervised classification.** Start with [selection, audit and DisCo](examples/supervised_config.example.json)
or [ensembles, working points and weighted diagnostics](examples/supervised_wp.example.json).

```bash
python main.py --config examples/supervised_wp.example.json
python -m utils.supervised --run_dir run --files new.root --output scored.root
```

- Use numeric scalar features, an integer `target` and integer `group_by` keys.
  Supply `data.validation` or use a random holdout of distinct groups. Only
  `selection.common` filters all labeled inputs. Other selection and audit rules
  apply to `data.train` before splitting, not to independent reference or test files.
- `disco.subset` selects a class, a pooled list of classes, `each` or `all`.
  The joint penalty uses squared distance correlation. Choose its strength on
  development data and check each protected distribution separately.
- `disco.mode: "per_variable"` instead computes each protected variable's
  squared distance correlation separately and combines them with optional
  nonnegative `weights` in protected-variable order (default equal weights).
  Its denominator is the fixed sum of weights, including variables whose
  current batch gives zero contribution. The default `joint` mode is unchanged.
- `seeds` trains models on the same split. `working_point.efficiency` sets a cut
  on the mean softmax score for `pos_class` (default 1) using validation positives
  or optional labeled `working_point.files`. Ties at the cut pass. Use `threshold`
  instead for a fixed cut. The test set never determines the cut.
- Replay preserves input order and adds `supervised_score` and `supervised_selected`.
  It checks the scaler and all model files without needing the training inputs.
  `utils.supervised.verify_supervised_run(run_dir)` also checks inputs and splits.
  For weighted diagnostics use event-level keys: weights are summed within each
  event and bin before squaring. Signed bins do not report a probability efficiency.

### Event weights (supervised JSON)

Add `event_weights` to a supervised config. For a synthetic ROOT example, run
`python examples/supervised_wp_cpu_demo.py --weighted --workdir demo-weights`.

```json
{
  "event_weights": {
    "train": {"expression": "generation * correction", "normalization": "mean_one"},
    "validation": {"expression": "generation * correction"},
    "calibration": {"expression": "generation"},
    "evaluation_role": "test",
    "evaluation": {"nominal": "generation * correction", "alternative": "alternate"},
    "weight_distribution": "divide_by_candidate_count",
    "evaluation_unit": "event",
    "bootstrap_reps": 500,
    "seed": 23
  }
}
```

- Each expression reads scalar ROOT branches **only in its role**. An omitted
  role has unit weights, not the weights of another role. Weight branches cannot
  be features or their dependencies. Inference still needs only the features.
  Weight arithmetic uses floating point before multiplication or subtraction,
  including for integer ROOT branches. Calibration uses `working_point.files`
  or validation positives, never test rows. Omit `calibration` for a fixed cut.
- Training, validation and calibration require finite nonnegative weights with
  positive total weight. `mean_one` divides by the role mean after distribution
  (default for training); `none` preserves the scale (default otherwise).
  Normalization changes the loss scale and plotted weights. Checkpoint and
  calibration ranks use unnormalized weights so rescaling cannot shift an
  exact efficiency boundary. Zero-weight scores cannot set the threshold.
  The loss is the minibatch mean of weight times per-row loss, not normalized
  by minibatch weight. With cross-entropy class weights the denominator remains
  the sum of target class weights. Nontrivial loss weighting requires a loss
  supporting `reduction="none"` and returning one value per row. Zero-weight
  rows contribute no classification loss but still enter preprocessing, batch
  normalization and the unweighted DisCo term. Accuracy is a raw row fraction.
- `per_candidate` (default) repeats each row's supplied weight. With
  `divide_by_candidate_count`, the same event weight must occur on all its
  candidates and is divided among surviving rows in the role. Use `group_by`
  for independent event keys. The default `evaluation_unit` is `candidate`;
  `event` requires common labels and weights within a group, counts its weight
  once, and uses the maximum score (any candidate passes). This also applies
  to calibration and the optional checkpoint metric, taking the maximum within
  the configured region. Losses and exported scores remain candidate-level.
- The evaluation role defaults to `test` when supplied, otherwise `validation`;
  a labeled `eval_only` pool can be requested. All weight variants use the
  same frozen cut. `weights.json` includes a score histogram, weighted ROC/AUC,
  efficiency, selected-sample purity and event-clustered yields. ROC points
  include the no-pass origin; its threshold is the next representable score
  above the maximum (`null` if there is none). Signed variants
  report yields and statistics only. SumW2 squares the summed contributions of
  each event, and Neff = SumW squared / SumW2 is a diagnostic, not a trial count.
  To report S/sqrt(S+B), add `expected_yields` with `signal` and `background`
  **preselection physical yields** inside `event_weights`, not MC row counts.
  These yields scale the significance only. `purity` always describes the
  selected weighted sample, not a projection to a different class mixture.
- Bootstrap draws resample events jointly across variants at fixed predictions
  and cuts; the report gives pointwise 95% percentile intervals and valid counts.
  Without `group_by` each row is independent. `weights.png` shows the effective
  weight distributions. Grouped K-fold also reports pooled `weighted` metrics
  on out-of-fold selections; existing `metrics` remain unweighted. The separate
  DisCo scan does not implement weighted scanning.

The JSON supervised trainer accepts optional `optimizer` (`name`: `Adam`, `AdamW`
or `SGD`; `args`: native PyTorch arguments except `lr`), `scheduler` (`StepLR` or
`ReduceLROnPlateau`, with `args`), and `early_stopping` (`patience`, `min_delta`).
The top-level `lr` is the sole initial learning rate. Defaults remain Adam, no
scheduler and the full epoch budget. By default checkpoints minimize validation loss;
the manifest records each epoch's learning rate and each seed's stop reason.

**Optional numerical encoding and checkpoint selection.** Add either or both keys
to a supervised JSON config. This example uses a generic validation observable;
omit `region` to evaluate all validation rows.

```json
{
  "profile_features": true,
  "encoding": {"mode": "standard_tree_ple", "bins": 16, "min_samples_leaf": 20},
  "model_selection": {
    "metric": "background_efficiency",
    "efficiencies": [0.45, 0.50, 0.55],
    "region": {"column": "observable", "low": 0.0, "high": 1.0}
  }
}
```

`standard`, `robust` and `quantile` transform individual columns. `ple` uses
quantile knots and `tree_ple` uses class labels to place splits. Each interval
encodes a clipped linear ramp from zero to one. `standard_ple` and
`standard_tree_ple` concatenate standardized inputs with the ramps. Start with
few bins on large datasets: dense input memory grows with the number of intervals.
Only training rows determine each fold's transform; inference reuses `scaler.npz`.
Set `append_valid_mask` inside `encoding` to distinguish imputed inputs. A padded
zero is not automatically identifiable as missing. Set `profile_features` to
record train-only input statistics in the manifest without changing the inputs.

The optional selection metric minimizes mean background acceptance across the
requested signal efficiencies. For each target it keeps the highest threshold
that reaches the target, including ties. The half-open region `[low, high)`
restricts **validation for checkpoint selection only**. It is not an input feature
or a training cut. Both classes must be present. The final `working_point` is
calibrated separately, not restricted to this region. Prefer independent
calibration files when comparing many configurations.

**Validation-only DisCo scan.** Run the synthetic ROOT CPU example with
`python examples/disco_scan_cpu_demo.py`, or call `utils.disco_scan.run_scan(config)`
and `python -m utils.disco_scan --config scan.json`. The scan JSON contains
`training` (a supervised config), `run_dir`, `lambdas` (including zero),
`efficiency`, optional named `regions` (selection expressions), `strata` (column
names), `bootstrap_reps`, and `bootstrap_seed`. `training.group_by` controls
paired bootstrap units independently of `strata`. Separate validation inputs must
contain the protected variables and scan-only region/strata columns; scan-only
columns need not appear in training inputs. Incompatible numeric types across
evaluation files that could promote integers to floats are rejected. Test inputs
and independent working-point files are rejected. Each point is replayable and `scan.json`/`scan.csv` record the
results and non-dominated background-retention/spectrum-deviation points; no
lambda is selected automatically. Without defined regions the Pareto status is
undefined. Bootstrap intervals condition on frozen models, scores and cuts.
After choosing and locking lambda using development data, train the locked setup
and use independent calibration and test samples in a separate supervised run.

The scan automatically writes `pareto.png/pdf`, `ks_by_variable.png/pdf`,
`scan_seeds.csv` and `scan.json`. Each point's `comparison.worst` contains
baseline and selected Dmax and their paired difference, with separate valid
bootstrap counts and 95% intervals in `bootstrap`; the selected interval is
the Pareto vertical interval, not the difference interval. `seeds` records each
model's independently fitted validation threshold and metrics; `seed_summary`
reports mean, standard deviation and valid count across seeds. The main point
metrics still use the ensemble's mean probability and its validation threshold.
These seed summaries describe variation, not an independent test-set estimate.

Re-render even an older saved report without ROOT or a model:

```bash
python -m utils.scan_plots path/to/scan.json path/to/new-plot-directory
```

Run the complete synthetic example, optionally retaining its new output directory:

```bash
OMP_NUM_THREADS=1 MPLBACKEND=Agg python examples/reporting_cpu_demo.py
OMP_NUM_THREADS=1 MPLBACKEND=Agg python examples/reporting_cpu_demo.py --output /tmp/deeplpa-report-demo
```

It trains a weighted two-variable scan using a noisy mass proxy and a separate
discriminant (neither protected variable is a model input), reads the seed and
paired-interval reports, renders current and simulated old reports, and runs grouped K-fold.
All generated data are synthetic; the small run and 30 bootstrap replicates
illustrate interfaces, not physics conclusions.

**Fixed-configuration grouped K-fold.** Supply a supervised config with only
`data.train`, a nonempty `group_by`, a `run_dir` that does not yet exist, and
either `working_point.efficiency` or a fixed `threshold`. Run:

```bash
python -m utils.supervised_kfold path/to/supervised.json --folds 5
```

`utils.supervised_kfold.run_grouped_kfold(config, folds=5)` is the Python API.
Outer test groups are disjoint from the inner training and validation groups;
each fold fits its own model, preprocessing and working point. The
`oof_predictions.npz` contains one out-of-fold prediction for each eligible row
and marks excluded rows; `kfold_summary.json` gives per-fold and pooled metrics.
This evaluates a fixed configuration, not a nested hyperparameter scan.

**CWoLa.** Configure two disjoint mixture selections and event keys in the
[CWoLa example](examples/cwola_config.example.json). Keep label-defining and
protected variables out of the features, including derived dependencies.

```bash
python -m cwola.cli train --config examples/cwola_config.example.json
python -m cwola.cli diagnose --run_dir output/run
python -m cwola.cli infer --run_dir output/run --files new.root --output_root inferred.root
```

Training rows receive out-of-fold scores. Other rows and external files use the
fold ensemble (`cwola_fold = -1`). Neither the mixture score nor its optional
conditional rank is a physical signal probability. Use `ablate` and `compare`
to study feature dependence and distribution changes.

## Training

Place training ROOT files under `DATA/train/` and inference files under
`DATA/infer/`. Each TTree entry represents an event or candidate row. Example (Bash syntax):

```bash
python main.py \
  --data_dir DATA --tree_name Tree1 \
  --scalar_branches mass,chisq --target_branches is_sig,is_bkg \
  --task classification --num_classes 2 --pos_class 0 \
  --model_class model.DRNmodfied.DRNmod \
  --model_args '{"width":256,"width2":64,"depth":4,"dropout":0.25}' \
  --loss_class model.FocalLoss.FocalLoss \
  --loss_args '{"signal_class":0,"alpha":0.9,"gamma":2.0}' \
  --val_ratio 0.25 --normalize --save_scaler outputs/scaler.npz \
  --early_stop_metric auc --early_stop_patience 5 \
  --epochs 100 --ckpt outputs/best.pt
```

`--array_spec '[tracks_pt,5],[tracks_eta,5]'` pads/truncates each array branch.
Array ordering is defined by the input files. Required input and target branches
must exist. Classification targets must be valid one-hot vectors or integer
class indices in `[0, num_classes)`. Training targets are required. For files in
`DATA/infer`, targets are optional even when `--target_branches` (or regression
`--reg_target_names`) is set for training: labels are loaded only if every
inference file contains all requested target branches. Otherwise the entire
inference sample is processed without labels and label-dependent metrics are
skipped. Required input features are still checked for every file.
Early-stopping metrics are `loss` and `auc`, accepting either case. Regression
uses validation loss. Batch-normalized models need training batches with more
than one event.

Optional grouped splitting can be enabled with `--group_branches runno,evtno`.
The specified branches must contain scalar integer values that preserve the
keys without precision loss. Identical composite keys across input files are
assigned to the same subset; rows are not merged or deleted, and grouping keys
are not automatically used as features. For classification tasks, DeepLPA performs group-level stratified splitting
(marking a group positive if any row matches `--pos_class` in binary tasks, or
using the group's majority class with ties broken by the smallest class index in
multiclass tasks). If group-level stratification cannot be satisfied for the
requested `--val_ratio` (for example, when a class has fewer than two distinct
groups or the validation split cannot hold all classes), DeepLPA logs a `[WARN]`
message and falls back to a random group split while still preserving strict
cross-file group isolation (never falling back to row-level splitting). Regression
uses random group splitting. `--val_ratio` is a proportion of distinct groups, not
candidate rows, so the resulting row fraction can differ, and binary ROC AUC is
undefined if a fallback validation subset contains only one class. This CLI
option is separate from the external analysis scripts used to generate the
frozen BESIII event-stratified benchmark split.

## Preprocessing and inference

With `--normalize`, the training/validation split is made before fitting the
mean and standard deviation on the training subset. The same statistics are
applied to validation and inference events. Save them with `--save_scaler`.
For normalized inference supply `--scaler_file outputs/scaler.npz`; this enables
normalization and takes precedence over fitting new statistics. Missing or
invalid scalers fail explicitly. Keep the feature names and ordering identical.

Use the same model configuration with `--mode infer --ckpt outputs/best.pt` and
the scaler above. For HPO, the winning model/loss configuration is recorded in
`best.parameters` in the results JSON. Models output logits; classification
probabilities are computed with Softmax during evaluation and inference.

## Outputs and metrics

The framework can save NumPy predictions and merged or per-file ROOT output,
including original branches and predictions. Probability branch numbering
remains one-based for compatibility: `pred_prob_1` corresponds to model class 0,
`pred_prob_2` to class 1, and so on. `pred_class` uses zero-based class indices.
An optional `is_train` branch records the training split.

`--plot_metrics` saves `training_metrics.png` and `training_metrics.pdf` with
loss, AUC, efficiency/purity, and best-checkpoint validation ROC panels. The
marked ROC point uses `--threshold` and `--pos_class`; multiclass ROC is
one-vs-rest. Add `--plot_train_auc` to evaluate a fixed training subset each
epoch and overlay its optimistic AUC and ROC. `--train_auc_max_samples` limits
that subset (default 100000; 0 uses all rows); `--split_seed` fixes the sample.
Single-class subsets have undefined ROC/AUC. The extra training evaluation is
disabled by default.

With `--mode train --store_root --save_pred outputs/pred.root`, training finishes
by exporting predictions from the saved best checkpoint to:

- `outputs/pred_train.root`: the complete input sample from `DATA/train` (existing output).
- `outputs/pred_train_subset.root`: only the events actually used for training.
- `outputs/pred_test_subset.root`: only the held-out events from the same split.
- `outputs/pred_infer.root`: the separate `DATA/infer` sample, when present (existing output).

Here `test_subset` is the validation subset selected by `--val_ratio` and
`--split_seed`, also used for early stopping; it is not an additional independent
test sample. No second split or prediction pass is performed. All three training
sample outputs contain an `is_train` flag (1 for training, 0 for held-out events),
the requested original branches, and predictions, in original input order.
With `--store_root_per_file`, the corresponding names are
`<input_stem>_pred.root`, `<input_stem>_train_subset.root`, and
`<input_stem>_test_subset.root`. Empty subsets still produce valid empty trees.
Trees requested by `--copy_extra_trees` are copied unchanged because their rows
need not correspond to main-tree events. HPO mode still returns after searching;
run normal training with the selected configuration to produce these outputs.

Binary AUC treats `--pos_class` as positive. Multiclass AUC is macro-averaged
one-vs-rest. `bkg_acc` is FP/(TN+FP); `bkg_rej` is one minus that rate;
`bkg_ratio` is FP/(TP+FP), the background fraction among selected events.

FOMLoss uses `-S/(n_signal*sqrt(S+B))` when `normalize_by_pos=True`, with
numerical stabilization. All counts/sums are per mini-batch; a batch with no
signal returns a differentiable zero loss. This corrects earlier releases,
which normalized S inside the square root and did not match the stated formula.

Data loading currently keeps features in memory; batch inference does not imply
streaming ROOT IO. Integrated Gradients explains a chosen output logit from a
zero baseline and reports signed mean attribution. Diagnostic examples here
describe interfaces rather than validated physics results.

## Strategy Python API

In addition to the supervised `main.py` CLI, the optional `strategy` package
provides an extensible Python registry for alternative training objectives
without altering the CLI. Built-in registered strategies are `"supervised"`
(`task` in `"classification"` or `"regression"`), `"cwola"`, and
`"masked_pretrain"` (`mask_ratio` in `(0, 1)`). Custom objectives subclass
`strategy.base.Strategy` (implementing `compute_loss(model, batch, *, generator=None)`)
and are registered and instantiated via:

```python
from strategy import build_strategy, register_strategy, validate_strategy_config

cfg = validate_strategy_config({"strategy": "masked_pretrain", "strategy_args": {"mask_ratio": 0.25}})
strat = build_strategy(cfg)
```

See [docs/STRATEGY_CONTRACT.md](docs/STRATEGY_CONTRACT.md) for the batch and
configuration schema contract. Run the CPU-only synthetic ROOT masked-reconstruction
example (using `examples/ssl_toy_config.json`, or pass `--check-config` to validate
the JSON configuration only) with:

```bash
python examples/ssl_toy_demo.py examples/ssl_toy_config.json
```

## Hyperparameter search and verification

See [HYPERPARAMETER_SEARCH.md](HYPERPARAMETER_SEARCH.md) for random, grid,
categorical TPE and Optuna search, pruning, journal files and visualization.
The optional search methods reuse one data split and initialize fresh models.
No notebook is bundled with this release.

Run the CPU-only synthetic supervised CLI self-check with:

```bash
python examples/supervised_cpu_demo.py
```

It exercises training, checkpoint and scaler reloading, and independent
unlabeled inference. The merged output retains synthetic `file_id` and
`entry_id` identifiers; the example checks per-row prediction and
variable-length branch alignment. This is a technical functionality check,
not a physics performance evaluation.

```bash
python -m unittest discover -s tests -v
```

Tests cover synthetic ROOT preprocessing and output, group-level stratified
splitting and fallback, strategy extensibility, the FOM formula/gradient,
early-stopping options, and hyperparameter-search behavior. Optuna/visualization
tests require their optional dependencies. These checks do not reproduce the
BESIII physics measurements or validate historical performance numbers.
