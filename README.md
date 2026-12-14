# Project_DeepLPA

An open-source software toolkit designed for event-level deep learning analysis
of high-energy physics data stored in the ROOT format.

## Installation

Use Python 3.9 or newer and a PyTorch build appropriate for your CPU/CUDA
environment. Install the base dependencies with:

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
