# Independent evaluation of ROOT scores

Run `python -m utils.evaluate --config evaluation.json` from the project root.
Paths are relative to the current directory. The output directory must be
new. Each tree contains labels, cuts, weights and scores on the **same rows**.
The evaluator never joins independent files by row number.

```json
{
  "tree_name": "Events",
  "target": "label",
  "pos_class": 1,
  "group_by": ["production", "event"],
  "evaluation_unit": "event",
  "development": ["development.root"],
  "samples": {"reference": ["held-out.root"]},
  "weights": {"nominal": "w", "alternative": "w * correction"},
  "cuts": {"loose": "x > 0", "baseline": "y > 0.5"},
  "models": {
    "BDT": {"score": "bdt", "working_point": {"objective": "signal_efficiency", "target": 0.7}},
    "NN": {"score": "nn", "working_point": {"objective": "asimov_sys", "background_relative_uncertainty": 0.1}}
  },
  "expected_yields": {"signal": 100, "background": 1000},
  "regions": {"window": "(mass >= 0.2) & (mass < 0.6)"},
  "observables": {"mass": {"column": "mass", "bins": [0, 0.2, 0.4, 0.6, 0.8, 1]}},
  "strata": ["period"],
  "bootstrap_reps": 500,
  "seed": 23,
  "run_dir": "comparison"
}
```

## Data and decisions

- Use integer labels and globally unique integer event keys. All classes except
  `pos_class` count as background. Files within a sample are concatenated.
  Repeated files and shared development/evaluation event keys are rejected.
  Named samples are reported separately, not pooled. The evaluator cannot
  audit the training of an external model: supply held-out scores.
- `cuts` are cumulative in JSON insertion order. Models start from the original
  preselection, not the last cut. The paired baseline is the last cumulative
  cut, or all rows if none. Each model accepts `score >= threshold`, including
  ties. Scores can be nonprobabilistic. Negate a lower-is-better score.
- The default unit is `candidate`. Use `group_by` to cluster uncertainties;
  otherwise rows are independent. The `event` unit requires common labels,
  weights and observable values within each event. Take the largest score;
  require one candidate to pass the entire cumulative cut sequence. Regions
  apply before aggregation. Each stratum and named region has a separate
  summary; empty regions are recorded.
- Supply `development` and `group_by` to scan thresholds. Only the nominal
  development weights are used and they must be nonnegative, with a positive
  total in each class. No alternative, region or held-out sample refits a cut.
  Omit development for cut-only evaluations or to replay `{"objective":"fixed",
  "threshold":0.7}` without scanning. Do not choose a cut on the evaluation ROC.

## Physics conventions

`signal_efficiency` takes the highest threshold attaining `target`;
`background_rejection` maximizes signal efficiency subject to the minimum
rejection `target`. Both use fractions in [0,1]. Other scan objectives are
`s_over_sqrt_sb`, `s_over_sqrt_b`, `punzi` (add `a`), `asimov` and `asimov_sys`
(add `background_relative_uncertainty`). Equal optima use the highest threshold.
Undefined points are excluded. S/sqrt(B) and Asimov are undefined at zero B.

Supply explicit preselection `expected_yields` for discovery objectives.
For the full sample, S and B are those yields multiplied by their respective
efficiencies. Punzi uses signal efficiency divided by `a/2 + sqrt(B)`; the
default reporting `a` is 3. The systematic Asimov counting formula uses
`sigma_B = background_relative_uncertainty * B`. Use common FOM parameters
for all comparisons. The same preselection yields are assumed for each sample
and hypothesis; no such normalization is inferred for subregions. Reported
purity is the weighted sample fraction, not a projected purity.

Signed variants report yields and uncertainties, never probability metrics.
For each model the paired difference is model minus baseline: sum contributions
within an event **before** squaring for the variance. Bootstrap intervals use
shared event draws across hypotheses within a scope at frozen thresholds.

## Outputs

- `report.json`: input fingerprints, configuration, locked working points,
  summary rows and matching details including ROC, grouped bootstrap intervals
  and optional before/after distributions with flow and invalid-value bins.
- `cutflow.csv`: per-selection counts, weighted yields, step and cumulative
  efficiencies, FOMs and paired deltas. `scan.csv`: development scan only.
- `report.pdf`: a page per sample, region and weight. `report.png`: first
  nonnegative group, or the first signed group if all weights are signed.
