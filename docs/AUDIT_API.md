# Audit your own scores

Install from the repository root with `python -m pip install .`.
The public `score_iql_bench.api` functions and the example below require only
NumPy. They accept your existing scores and group labels; no model training or
reinforcement-learning dataset is needed.

## Run the example

From the repository root:

```bash
python examples/audit_scores.py --demo --out audit.json
python examples/audit_scores.py --input scores.npz --out audit.json
python examples/audit_scores.py --demo --budgets 0.05 0.12 --fir-targets 0.05 0.10 --recall-targets 0.50
```

Use either `--demo` or `--input`. Omit `--out` to print JSON to standard output.
The demo has four illustrative rows and reports rare-clean FIR `0.24` and
dense-corrupt recall `0.0` at the global intervention budget `0.12`.

Prepare `scores.npz` with NumPy:

```python
import numpy as np

np.savez_compressed(
    "scores.npz",
    score=np.array([0.9, 0.7, 0.2, 0.1]),
    is_rare=np.array([True, False, True, False]),
    is_dense=np.array([False, True, False, True]),
    is_corrupt=np.array([False, True, False, False]),
)
```

Replace the arrays with your own row-aligned values. The example script is a
command-line adapter to the existing Python functions.

## Array contract

All arrays refer to the same samples, in the same order, with shape `(N,)`.

| Array | Type and meaning |
| --- | --- |
| `score` | Finite real numbers. Larger values mean a sample is more likely to be flagged or selected for intervention. Negate a score whose direction is reversed. |
| `is_rare` | Boolean membership in your fixed rare-support group. |
| `is_dense` | Boolean membership in your fixed dense-support group. This need not be the complement of `is_rare`. |
| `is_corrupt` | Boolean known corruption labels: `True` for a corrupt sample. |
| `support_score` | Optional finite real numbers used as the matching axis. The example enables caliper matching with width `0.02` when this array is present. |

Both the Python API and the example check shapes, finite real scores, boolean
label dtypes, and a nonempty dataset. `detector_report` requires at least one
sample in each of these groups:

```python
rare_clean = is_rare & ~is_corrupt
dense_corrupt = is_dense & is_corrupt
common_clean = ~is_rare & ~is_corrupt
```

The third group includes all clean samples outside `is_rare`. For an audit using
only rare-clean and dense-corrupt rows, call `operating_audit` instead.
Keep the same row selection and ordering when passing multiple scores. Shape
checks cannot detect shuffled rows: join your scores and labels by sample ID
before creating these arrays. Invalid inputs raise `ValueError` with the
offending field. Integer 0/1 labels are rejected; convert verified labels to
boolean explicitly. The API never drops nonfinite rows silently.

## Freeze support and group labels

Choose the support representation and rare/dense membership once, before the
corruption or detector comparison you want to audit. Save that support vector,
the group masks, and stable row identifiers. Reuse the masks for every detector
and apply the same row-index selection to all arrays when subsetting data.

You can supply an existing support vector or compute one with
`knn_support_score(features)`, where `features` has shape `(N, D)`:

```python
from score_iql_bench.api import knn_support_score

# Compute once on the reference batch before creating comparison arms.
frozen_support = knn_support_score(reference_features)
```

For more than 5,000 rows, the default scorer uses SciPy's nearest-neighbor tree;
install it with `python -m pip install scipy`. Smaller batches use NumPy.
PyTorch is not needed for either path.

This function returns a `(N,)` vector in `[0, 1]`, with larger values indicating
greater rarity. Use your chosen group rule to create boolean `is_rare` and
`is_dense` masks, then save and reuse them. The scorer standardizes the batch
passed to it; retain its original output when you want a frozen support view.

The `support_score` argument to `detector_report` is a separate choice of matching
axis. It can contain the saved support vector or another documented support view
of the observed batch. Passing it leaves your supplied group masks unchanged.
Record its source and scale with your experiment inputs. The caliper is measured
in that scale's units.

## Call the Python API

```python
import numpy as np
from score_iql_bench.api import detector_report

with np.load("scores.npz", allow_pickle=False) as data:
    score = data["score"]
    is_rare = data["is_rare"]
    is_dense = data["is_dense"]
    is_corrupt = data["is_corrupt"]

report = detector_report(
    scores={"my_detector": score},
    is_rare=is_rare,
    is_corrupt=is_corrupt,
    is_dense=is_dense,
)

metrics = report["my_detector"]
point = metrics["operating_audit"]["budget_frontier"]["0.12"]
print(point["rare_clean_fir"], point["dense_corrupt_recall"])
```

Pass additional named `(N,)` score vectors in `scores` to compare detectors with
the same masks. Each name receives its own result dictionary. Scores must be a
nonempty mapping with nonempty string names.

## Read budget and fixed-operating-point results

`operating_audit.budget_frontier` uses a global expected intervention budget over
all `N` samples. Samples tied at the selection boundary receive the same
fractional selection probability. For budget `0.12`, read:

| Field | Meaning |
| --- | --- |
| `rare_clean_fir` | Mean intervention probability among rare-clean samples. |
| `dense_corrupt_recall` | Mean intervention probability among dense-corrupt samples. |
| `critical_error` | `rare_clean_fir + 1 - dense_corrupt_recall`. |
| `critical_error_lambda` | Weighted versions for weights `0.25`, `0.50`, and `0.75`. |

The default budget keys are `0.01`, `0.03`, `0.05`, `0.08`, `0.10`, `0.12`,
`0.15`, `0.20`, `0.25`, and `0.30`. To choose budgets directly:

```python
from score_iql_bench.api import operating_audit

audit = operating_audit(
    score,
    rare_clean=is_rare & ~is_corrupt,
    dense_corrupt=is_dense & is_corrupt,
    budgets=(0.05, 0.12, 0.20),
    fir_targets=(0.05, 0.10, 0.20),
    recall_targets=(0.25, 0.50, 0.75),
)
```

This smaller API requires nonempty, disjoint rare-clean and dense-corrupt groups
(REC and DEC). Other rows still count toward a global budget. All budgets and
targets must be finite values in `[0, 1]`; they are never silently clipped.
Result keys use two decimal places, and values that would produce duplicate
keys are rejected. Pass an empty tuple to skip an operating-point family.
The same three keyword arguments are accepted by `detector_report`.
Fixed operating points return both REC FIR and DEC recall:

```python
# Dense-corrupt recall at rare-clean FIR exactly 0.05.
at_fir = audit["fixed_rare_clean_fir"]["0.05"]
print(at_fir["rare_clean_fir"], at_fir["dense_corrupt_recall"])

# Rare-clean FIR at dense-corrupt recall exactly 0.50.
at_recall = audit["fixed_dense_corrupt_recall"]["0.50"]
print(at_recall["dense_corrupt_recall"], at_recall["rare_clean_fir"])
```

These operating points interpolate selection probabilities within boundary
ties. Fixed FIR maximizes recall among upper-tail rules at that exact FIR;
fixed recall minimizes FIR at that exact recall. At recall zero, no rows are
selected. At FIR zero, positive rows above every negative score can still be
selected. Constant scores give the same intervention probability to every row.
These are expected rates, computed deterministically without sampling or a
random seed. `unique_score_count` and `largest_tie_fraction` describe score ties.

To obtain per-row intervention probabilities at a global budget:

```python
from score_iql_bench.api import randomized_top_budget

probabilities = randomized_top_budget(score, budget=0.12)
assert np.isclose(probabilities.mean(), 0.12)
```

`randomized_fixed_fir(score, positives, negatives, target_fir)` returns
`(fir, recall)`, and `randomized_fixed_recall(score, positives, negatives,
target_recall)` returns `(recall, fir)`. For this audit, pass `dense_corrupt`
as positives and `rare_clean` as negatives.

`detector_report` additionally returns `corruption_auc` and group AUCs. Its
top-level `rare_clean_fpr`, `common_clean_fpr`, and `dense_corrupt_recall` use
the score's 0.88 quantile as a threshold, including every boundary tie. Use the
nested `operating_audit` fields above for exact expected-budget results.

In the command-line example's JSON, the corresponding path is
`report.user_score.operating_audit.budget_frontier["0.12"]`.

## Add support matching

Include `support_score` in the input NPZ to enable matching in the example, or
pass it explicitly to the Python API:

```python
with np.load("scores.npz", allow_pickle=False) as data:
    support_score = data["support_score"]

report = detector_report(
    scores={"my_detector": score},
    is_rare=is_rare,
    is_corrupt=is_corrupt,
    is_dense=is_dense,
    support_score=support_score,
    support_match_mode="caliper",
    support_match_caliper=0.02,
)
metrics = report["my_detector"]
print(metrics["matched_support_rare_n"], metrics["matched_support_dense_n"])
print(metrics["matched_support_paired_concordance"])
```

Caliper matching pairs rare-clean and dense-corrupt rows without replacement,
using their support values. Every retained pair has an absolute support gap at
most `0.02`. The same pairs are used for all named detector scores. Set the
caliper in your support vector's units; the CLI accepts `--caliper 0.02`.
The Python default `support_match_mode="range"` instead restricts both groups
to their shared support interval; explicitly choose `"caliper"` for paired
concordance and pair-gap metrics as in this example.

Read `matched_support_rare_n` and `matched_support_dense_n` for retention,
`matched_support_rare_dense_auc` for pooled matched-group AUC, and
`matched_support_paired_concordance` for the fraction of pairs in which the
dense-corrupt score is larger, with half credit for a tie.
`matched_support_pair_mean_abs_gap` and `matched_support_pair_max_abs_gap`
describe the support gaps.

For a separate balance report, including optional row-aligned covariates:

```python
from score_iql_bench.api import matching_balance_report

balance = matching_balance_report(
    support_score,
    rare_clean=is_rare & ~is_corrupt,
    dense_corrupt=is_dense & is_corrupt,
    caliper=0.02,
    covariates={"state": states},  # shape (N, D)
)
print(balance["matched_pair_n"], balance["rare_clean_retained_fraction"])
```

A caliper may retain zero pairs when the two support distributions are separated.
The matching counts then remain zero and unavailable matched metrics are `NaN`
in the Python result. The example converts nonfinite values to JSON `null` and
writes strict JSON. Read `null` as an unavailable metric. Its
`support_matching` metadata records whether matching ran and the chosen caliper;
the metadata is part of the example's output wrapper.
