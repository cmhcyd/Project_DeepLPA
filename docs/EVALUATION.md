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
    "NN": {"score": "nn", "working_point": {"objective": "asimov_sys", "background_relative_uncertainty": 0.1, "min_background_neff": 5}}
  },
  "expected_yields": {"signal": 100, "background": 1000},
  "regions": {"window": "(mass >= 0.2) & (mass < 0.6)"},
  "observables": {
    "mass": {"column": "mass", "bins": [0, 0.2, 0.4, 0.6, 0.8, 1]},
    "cosine": {"column": "angle", "bins": [-1, -0.5, 0, 0.5, 1]}
  },
  "joint_observables": {"phase space": ["mass", "cosine"]},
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

For FOM scans, `min_background_neff` optionally excludes points with too little
development MC support. The default is zero; 5 above is illustrative, not a
universal validity criterion. Choose it before looking at held-out results.
For each threshold the scan reports `(sum W)^2 / sum W^2`, with `W` the sum
of passing background weights per event. Empty support is recorded as zero.
Every trial remains in the scan; if none qualify, optimization fails rather
than silently relaxing the requirement. This is not the expected background B.

Supply explicit preselection `expected_yields` for discovery objectives.
For the full sample, S and B are those yields multiplied by their respective
efficiencies. Punzi uses signal efficiency divided by `a/2 + sqrt(B)`; the
default reporting `a` is 3. The systematic Asimov counting formula uses
`sigma_B = background_relative_uncertainty * B`. This is the asymptotic
on/off Poisson profile likelihood, not an exact small-sample p-value.
Use common FOM parameters
for all comparisons. The same preselection yields are assumed for each sample
and hypothesis; no such normalization is inferred for subregions. Reported
purity is the weighted sample fraction, not a projected purity.

Signed variants report yields and uncertainties, never probability metrics.
For each model the paired difference is model minus baseline: sum contributions
within an event **before** squaring for the variance. Bootstrap intervals use
shared event draws across hypotheses within a scope at frozen thresholds.

## Joint efficiency diagnostics

`joint_observables` combines at least two distinct named axes from `observables`.
Only occupied cells are stored, with zero-based indices in the configured order.
Every bin is left-closed and right-open except for the final inclusive edge.
`outside` counts entries with any nonfinite or out-of-range coordinate.
The reference efficiency is the ratio of weighted sums **inside the grid**.
`max_relative_deviation` is the largest absolute deviation of a cell efficiency
divided by this reference from one. It is undefined for zero reference efficiency.
Cells without a positive denominator and signed variants carry no probability.
The cell error is the paired event-cluster estimate; there is no simultaneous
confidence band. Check cell counts before interpreting a large deviation.

## Group-cross-fitted shape probe

Run `python examples/dalitz_probe_demo.py demo-dalitz` for a synthetic
three-body example with flat one-dimensional signal efficiencies and a
checkerboard selection in the plane. To adapt it, define observables by
`column` or a scalar `expr` and select the axes and decisions to probe:

```json
{
  "observables": {
    "s12": {"expr": "m12 ** 2", "bins": [0, 0.2, 0.4, 0.6, 0.8, 1]},
    "s23": {"expr": "m23 ** 2", "bins": [0, 0.2, 0.4, 0.6, 0.8, 1]}
  },
  "joint_observables": {"Dalitz": ["s12", "s23"]},
  "shape_probe": {"axes": ["s12", "s23"], "selections": ["baseline", "NN"], "folds": 4,
                  "bootstrap_reps": 1000, "permutation_reps": 1999}
}
```

The probe predicts **passing a frozen selection**, separately within signal
and background. It does not predict the physical class. Use physics coordinates,
not copies of the selection decision. The target, event keys and selected model
score branches cannot be probe axes. Coordinates are unbinned: every finite
point with positive nominal weight is used, even outside the plotted range.
The probe covers the full sample, not individual regions or weight variations.

Supply `development` and `group_by` even for fixed thresholds or cuts alone.
Development files must include the requested coordinates and any branches
needed for cumulative cuts through the last requested step. The seed shuffles
distinct development event keys into balanced folds. Each 48-tree ExtraTrees
classifier predicts its excluded fold; all candidates of an event stay together.
The JSON records fold sizes and weighted AUCs. The arithmetic mean of fold
AUCs describes the probe conditional on the locked thresholds, which may have
been optimized on the entire development set. It is not a held-out estimate.

All fits finish **before** evaluation files are opened. On each independent
sample the probe averages fold probabilities before computing weighted AUC.
An AUC near 0.5 does not establish independence; a high AUC indicates a
predictable selection pattern, not a significance or an improved classifier.
Missing pass/fail support yields null rather than an invented AUC. Negative
nominal development weights are rejected; signed evaluation samples have no
probe AUC. The optional `shape_probe.csv` and PDF compare the two estimates;
`shape_probe.png` previews the first sample.

Both resampling counts inside `shape_probe` default to zero and are independent
of the top-level cut-flow bootstrap. They apply only to held-out samples,
conditional on the fitted probe and frozen selection, not to training variation.

- `bootstrap_reps`: resample whole eligible events with replacement within
  each physical class. Keep all their candidates and original nominal weights.
  `ci95_low` and `ci95_high` are the 2.5% and 97.5% quantiles of valid AUCs.
  Inspect `bootstrap_valid`: draws missing pass or fail are omitted. No interval
  is given with fewer than two valid draws or fewer than two events on either
  side. A degenerate interval at perfect separation is not a coverage guarantee.
- `permutation_reps`: enable only if pass/fail labels are exchangeable under
  the null within each class. The test requires one eligible observation per
  event and equal weights. It shuffles decisions against frozen scores, counts
  absolute departures from 0.5 at least as large as observed (including ties),
  and reports `(count + 1)/(reps + 1)`. These are unadjusted two-sided p-values.
  Do not pool nonexchangeable production periods or select the smallest p-value
  across many axes, samples or cuts as a discovery test.

The synthetic demo includes a weak alternating 45%/55% pass probability,
an independent flat control and a deterministic checkerboard. These are
single seeded checks, not a power or coverage study.

## Outputs

- `report.json`: input fingerprints, configuration, locked working points,
  summary rows and matching details including ROC, grouped bootstrap intervals
  and optional before/after distributions with flow and invalid-value bins.
- `cutflow.csv`: per-selection counts, weighted yields, step and cumulative
  efficiencies, FOMs and paired deltas. `scan.csv`: development scan only.
- `report.pdf`: a summary per sample, region and weight plus two-axis efficiency
  maps for unsigned cuts and models. Higher-dimensional grids are in JSON.
  `report.png`: first
  nonnegative group, or the first signed group if all weights are signed.
