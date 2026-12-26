# Strategy extension contract

The strategy layer is opt-in. The masked-pretraining toy runner and additive supervised physics losses use the same registry. Legacy training, HPO and inference require no strategy configuration.

## Additive supervised physics losses

Add this field to a supervised configuration. Each term has a unique display
name, positive coefficient, registered strategy, optional `strategy_args` and
an optional list of raw scalar training branches.

```json
{
  "physics_losses": {
    "Mass moment": {"strategy": "background_moment", "coefficient": 5.0, "auxiliary_columns": ["mass"]}
  }
}
```

`background_moment` uses positive-weight background rows of each minibatch.
It penalizes `Cov_w(p_signal, x)^2 / Var_w(x)` and returns differentiable zero
for fewer than two usable rows or constant x. It targets linear dependence,
not general shape independence. Check held-out shapes separately. The existing
DisCo term is unchanged; training weights do not turn it into weighted DisCo.

Register custom Python classes in the training process before calling
`main.train_supervised(config)`. For example, to penalize the weighted second
moment of background scores, register this term and set its `strategy` to
`background_tail`, omitting `auxiliary_columns`:

```python
from strategy import Strategy, register_strategy

class BackgroundTail(Strategy):
    def compute_loss(self, model, batch, *, generator=None):
        pos = batch['pos_class']
        p = batch['predictions'][:, pos]
        w = batch['event_weights'] * (batch['targets'] != pos)
        return (w * p.square()).sum() / w.sum() if w.sum() > 0 else p.sum() * 0

register_strategy('background_tail', BackgroundTail)
```

The training-only batch adds `logits`, softmax `predictions`, `pos_class`,
effective nonnegative `event_weights` (ones by default), integer `group_ids`
and the term's own `auxiliary_columns` mapping. Rows are shuffled together;
an event can span minibatches. `model(batch['features'])` returns the cached
logits, not a second stochastic forward. Terms must return finite scalar
tensors connected to these logits. Auxiliary values must be finite and not
configured missing sentinels. Direct and derived feature overlaps are rejected.
Inference needs no strategy registration, targets, weights or auxiliary columns.

Each seed's history records batch-size-weighted epoch means of raw terms in
`physics_losses`. Total training loss is classification plus lambda times
the DisCo penalty plus each term times its coefficient. `losses.png` shows
these scaled contributions. Validation, checkpoint selection and calibration
retain their original objectives. Archive external strategy sources separately.

## Training boundary

`strategy.base.Strategy.compute_loss(model, batch, *, generator=None)` returns one finite, differentiable scalar tensor. The caller moves model/data to the chosen device, manages train/eval mode, RNG, optimization, metrics and checkpoints. A stochastic strategy uses the supplied RNG when present (on the device where it draws). The strategy must not mutate its batch or optimize the model. Data loading, splitting, preprocessing and ROOT output stay outside the strategy.

| `StrategyBatch` key | Meaning |
| --- | --- |
| `features` | Required floating tensor `[B, F]`; columns follow the runner's explicit feature order. |
| `valid_mask` | Optional boolean tensor `[B, F]`, true for genuine values. Required for masked pretraining. Derive padded array columns from original lengths after truncation, not by comparing values to the padding sentinel. Scalar columns are true. |
| `targets` | Physical class indices, valid one-hot labels, or regression targets. Only supervised batches contain this key. |
| `mixture` | Binary integer vector `[B]` identifying a mixed sample (0/1), not an event's physical class. Only CWoLa batches contain this key. |

Keys used by a strategy must have matching batch dimensions and be on the same device. Invalid or missing required inputs fail clearly; never invent labels. Separate training, validation and independent evaluation before fitting preprocessing. Masking and mixed-sample membership must not use held-out truth. Labels, mixture/domain tags and metadata that define the sample must not be included as model features.

## Registry and JSON

Expose a local `register_strategy(name, cls)` registry hook and `build_strategy(config, **runtime_args)` builder. Built-ins use stable, case-sensitive names; deployments can register a `Strategy` subclass explicitly in Python. Reject empty/duplicate registration, non-strategy classes, unknown names, unknown configuration fields, malformed types, and invalid constructor options. JSON selects a registered name, not an import path or executable expression. The following describes the opt-in runner's config, not a new legacy CLI flag:

```json
{"strategy": "masked_pretrain", "strategy_args": {"mask_ratio": 0.25}}
```

`strategy` is required; `strategy_args` is an optional JSON object (default `{}`). `validate_strategy_config(config)` checks the registered schema without constructing the strategy or coercing values. `supervised` accepts only `task` (`classification` or `regression`); `cwola` accepts no options; `masked_pretrain` accepts numeric `mask_ratio` strictly between 0 and 1 (no strings or booleans). The builder reuses the validator and passes options to the constructor. Python-only runtime arguments (e.g. the supervised criterion) are injected separately; collisions are rejected. A custom strategy that exposes JSON options registers their predicates with `register_strategy(name, cls, schema={"option": predicate})`; without a schema it accepts no JSON options. Required runtime objects are checked when building the strategy. Seed, split, feature selection, optimizer and output paths are runner settings, not strategy options.

```sh
python examples/ssl_toy_demo.py --check-config examples/ssl_toy_config.json
python examples/ssl_toy_demo.py --submit examples/ssl_toy_config.json
```

The opt-in toy runner accepts only `masked_pretrain`. Invalid JSON, duplicate fields and invalid options exit before training or calling `sbatch`. The submitted job uses the validated JSON snapshot, not the original file; its Python environment and checkout must be visible on the worker. The legacy supervised submission script is unchanged.

| Registered name | Objective and model contract |
| --- | --- |
| `supervised` (`SupervisedStrategy`) | Use the caller's criterion on `model(features)` and `targets`. Classification uses raw logits `[B, C]` and converts validated class indices/one-hot targets to class indices as in legacy training. Regression passes predictions and target tensors with matching shapes to the criterion. The opt-in path does not substitute for legacy diagnostics, HPO or export. |
| `cwola` (`CWoLaStrategy`) | Two-class cross-entropy on raw logits and integer mixture IDs. Each training batch must contain both mixtures (including the final batch); use an appropriate sampler or drop an incomplete batch. No physical targets are supplied to the objective. Physics interpretation as a ranking requires distinct class fractions and shared class-conditional feature distributions across the mixtures. Mixture scores are not calibrated physical posteriors; physical AUC, if reported, must be labeled and computed separately on held-out truth. |
| `masked_pretrain` (`MaskedPretrainStrategy`) | Predict a `[B, F]` reconstruction of the original features from a corrupted input. Require a finite `mask_ratio` strictly between 0 and 1. Draw a corruption mask only on valid positions and ensure at least one is selected per nonempty batch; an all-invalid batch is an error. Use constant fill (e.g. zero) for both padded and corrupted inputs, then compute mean squared error by indexing only `corruption_mask & valid_mask`. Changing values in padding must not affect loss or gradients. No truth targets or mixture IDs are needed. |

The pretraining head returns reconstructions, not classifier logits. Only explicitly creating and evaluating a downstream task head could support classifier metrics or prediction export; neither follows from reconstruction loss alone. The flat feature contract is a `ponytail:` use the supplied mask for pad validity; extend the batch contract explicitly if a sequence model needs attention masks or structured tensors.

## ROOT compatibility and extensions

- The caller owns feature extraction and uses unshuffled original-file/event order for export. Preserve the existing TTree names, original branches and extra trees, one-based `pred_prob_N` versus zero-based `pred_class`, regression column naming, and `is_train` from the actual training split. `test_subset` is held-out validation, not independent test. Do not write a reconstruction or mixture score into legacy physical-prediction branches.
- DANN is an extension, not a registered implementation. It needs an explicit domain label and a separate mask indicating available task labels; a suitable model exposes a task head and a domain head over shared features, with gradient reversal on the domain path. Both losses, domain weights/scheduling and source/target sampling would need validation; domain metadata is not a feature.
- nnPU is likewise not implemented. It needs explicit positive/unlabeled cohort membership, a specified and validated positive prior, and batches containing both cohorts or a documented sampling policy. An unlabeled event is not a negative label. Add nonnegative risk and prior/sampling tests before registration.

## Review checks

Verify that bad configs fail before training, padding changes neither loss nor gradients, a seeded toy run gives finite and improving objectives, and physical truth is absent from unlabeled strategy batches. Run `python -m unittest discover -s tests -v` to retain legacy coverage. Neither a toy run nor the extension interface validates performance on a physics channel.

The `strategy` package imports PyTorch even when importing `strategy.base`. Run this dependency and interface smoke check in an environment with the project's PyTorch dependency installed; it needs no data:

```bash
python -c 'import inspect, torch; from strategy.base import Strategy; from strategy import build_strategy; assert inspect.isabstract(Strategy); assert build_strategy({"strategy": "cwola"})'
```
