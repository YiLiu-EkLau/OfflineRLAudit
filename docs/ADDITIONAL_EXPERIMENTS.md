# Run the additional experiments

Run commands from the package root in Bash after the [experiment environment setup](ENVIRONMENT.md). Use a separate output directory for each configuration.

| Experiment | Data | Additional runtime | Main output |
|---|---|---|---|
| Known support | Generated in process | NumPy, SciPy, PyTorch | `summary.json`, `per_seed.csv` |
| Replay and navigation diagnostics | Three full D4RL HDF5 files | PyTorch; no environment evaluation | `summary.json`, test diagnostics |
| Support coordinate sensitivity | Three 100k prefixes and score caches | CUDA PyTorch | `summary.json`, `metrics.csv` |
| Cohort cutoff sensitivity | Completed support sweep | NumPy, SciPy | `summary.json`, `summary.csv` |
| Soft cohort membership | Three score caches | NumPy, SciPy | `continuous_audit.json` |
| Complete RIQL/RDT | Hopper and Walker2d full HDF5 | Official method source, legacy Gym/D4RL/MuJoCo, CUDA | `all_runs.csv`, repair summaries |
| Computational cost | Full Hopper HDF5, at least 1M rows | CUDA PyTorch, psutil, Linux CPU affinity | `summary.json`, measurements |

## 1. Obtain public data

Download the six HDF5 files with the [dataset instructions](DATASETS.md). The complete-algorithm and replay/Maze runners read these files directly from `data_full/`.

For support sensitivity and soft-cohort analysis, export the original 100k
prefixes with the existing converter:

```bash
for task in hopper halfcheetah walker2d; do
  python scripts/export_d4rl_hdf5_npz.py \
    --hdf5 "data_full/${task}-medium-v2.hdf5" \
    --out "data/${task}_medium-v2_official_100k.npz" --max-n 100000
done
```

The converter retains the source arrays `observations`, `actions`, `rewards`,
`next_observations`, `terminals`, and `timeouts` in their original order. It
requires all six fields and preserves timeout rows in these diagnostic prefixes.

## 2. Build the shared score caches

This prerequisite serves both the support sweep and the soft-cohort experiment.
It fits reward residuals and constructs four score variants for each placement
arm; it does not train a policy.

```bash
python experiments/support_sensitivity/run_audit_runtime.py \
  --data-dir data --out-dir results/runtime \
  --tasks hopper halfcheetah walker2d --device cuda --threads 8 --epochs 10
```

The command writes `{task}_scores_c2026_s0.npz` for each task. Each cache contains
the frozen support coordinate, clean and corrupted residuals, four calibrated
score variants, and cohort/corruption labels for both placement arms. Settings
are placement seed 2026, perturbation seed 9001, detector seed 0, three folds,
12% corruption, 8% REC, support cutoffs .55/.75, and 10 epochs. Keep these caches
separate from the single-arm caches produced by the computational-cost runner.
Keep each `{task}_runtime.json` beside its NPZ: downstream commands read its
sample count and fitting settings. They reject reduced test caches, missing
score variants, nonfinite arrays, and inconsistent cohort masks.

## 3. Support coordinate and cutoff sensitivity

Run both the rebuilt-placement and fixed-score cohort comparisons:

```bash
python experiments/support_sensitivity/run_support_conclusions.py \
  --data-dir data --cache-dir results/runtime \
  --out runs/additional/support_sensitivity
```

This command uses CUDA and eight CPU threads. It evaluates three tasks, three
placement seeds (2026, 2027, 2028), four score calibrations, and seven support
settings: the baseline 21st non-self neighbor, the 11th and 41st neighbors,
projection dimensions 4/8/12, and projection seeds 0/1/2. All other fitting and
corruption settings stay fixed. The complete output has 1,008 metric rows.

To rebuild summaries from the generated records without fitting:

```bash
python experiments/support_sensitivity/run_support_conclusions.py \
  --out runs/additional/support_sensitivity --summarize-only
```

The output includes `summary.json`, `summary.csv`, `paired_differences.csv`,
`metrics.csv`, and per-task coordinate and score caches. To obtain the support
ranges, select `armwise_conditional`, then take the minimum and maximum of
configuration means for `recall_fir0.10` and `recall_b0.12`, separately for
`rebuilt_placement` and `fixed_score_regrouping`. Multiply rates by 100 for
percentage points.
Summary rebuilding requires all 1,008 distinct cells and rejects partial or
duplicated records.

Next, scan the 25 REC/DEC cutoff pairs using the completed support sweep:

```bash
python experiments/threshold/run_threshold_scan.py \
  --support-cache runs/additional/support_sensitivity \
  --out runs/additional/cohort_cutoffs --fast
```

The runner consumes all three placement seeds. Metric definitions come from
`score_iql_bench/_metrics.py`; `--metric-source` selects an alternative standalone implementation.
The grid is REC quantiles .45/.50/.55/.60/.65 and DEC quantiles
.65/.70/.75/.80/.85, with both 8,000 sampled REC members and all eligible REC.
The command writes 3,600 metric rows, `paired_differences.csv`, `summary.csv`,
`summary.json`, and `original_cohort_anchors.csv`. The `ranges` entries in `summary.json`
provide the configuration minima/maxima. Use a new output directory to rerun a
scan; the script rejects an already initialized directory.

## 4. Known-support distributions

Check the synthetic data and metric invariants, then run the full configuration:

```bash
python experiments/support_truth/run_support_truth.py --self-test
python experiments/support_truth/run_support_truth.py \
  --out runs/additional/known_support --device cuda --workers 4 --threads 4
python experiments/support_truth/run_support_truth.py \
  --out runs/additional/known_support --summarize-only
```

Defaults generate 100,000 independent fitting samples and 100,000 evaluation
samples for each of 60 cells: observed dimension 8/32/128, Gaussian mixtures or
separated slabs, fixed-eight or full intrinsic dimension, and data seeds
7101–7105. The behavior model uses 10 epochs. Dimension-eight intrinsic settings
are equivalent controls. `--save-arrays` additionally retains compressed score
arrays for later analysis.

`cells/` holds per-data-seed records. `per_seed.csv` has the flattened metrics;
`summary.json` has 96 condition/target/method summaries. For each density target
and response method, take the largest absolute **five-seed mean** of
`fir_budget12_error` or `recall_budget12_error` across conditions, and multiply
by 100. The summary uses five-seed means for each condition.

## 5. Replay and navigation diagnostics

Use the full replay and Maze HDF5 files from step 1:

```bash
python experiments/generality/run_generality.py self-test
python experiments/generality/run_generality.py prepare \
  --data-dir data_full \
  --out runs/additional/datasets --device cuda --threads 4
python experiments/generality/run_generality.py summarize \
  --prepared runs/additional/datasets
```

The preparation command computes all nine diagnostic pairs and writes
`summary.json`. It uses the first and last 100,000 valid source records, separated
by at least 1,000 original rows. Timeout transitions are removed according to
the runner's original conversion; support standardization, projection, tree,
and scaling are fitted on development data. Testing uses placement seeds
74101–74103, three-fold residual fitting, 10 epochs, and 12% corruption. Maze
rewards receive balanced additive shifts of +/-1; replay rewards use +/-0.1
development-reward standard deviations.

Read `dense_minus_random` in `summary.json` and select method
`armwise_conditional`. Its `auc`, `recall_budget12`, and `recall_fir10` entries
contain per-task paired means and 95% t intervals. Multiply rates by 100 for
percentage points. Check `diagnostic_pairs_completed == 9` and `smoke == false`.
The `prepare` command produces the diagnostic results; `summarize` rebuilds
their task-level summary.

## 6. Soft cohort membership

Reuse the three caches from step 2:

```bash
python experiments/policy/run_soft_cohorts.py continuous \
  --cache-dir results/runtime --out runs/additional/soft_cohorts
```

`continuous_audit.json` contains 48 entries in `cache_per_cell`: three tasks,
two placements, four response scores, and two interventions. The interventions
are exact top-12% deletion and `1-exp(-2.8*score)`. Bandwidths are
.025/.05/.10; support-percentile noise has SD .01 with ten seeds 29001–29010.
The experiment holds scores and interventions fixed.
All three task caches and all four scores per arm are required; missing inputs
raise an error before new output files are written.

Summarize the boundary-noise changes and unperturbed soft/hard differences:

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np
x = json.loads(Path("runs/additional/soft_cohorts/continuous_audit.json").read_text())
rows = x["cache_per_cell"]
assert x["complete_requested_sources"] and len(rows) == 48
for cohort in ["hard_pool", "0.025", "0.05", "0.1"]:
    jitter = [100 * np.mean([r["boundary_jitter_mean_absolute_error"][cohort][m]
                            for r in rows]) for m in ["rec_fir", "dec_recall"]]
    shift = None if cohort == "hard_pool" else 100 * np.mean([
        abs(r["smooth"][cohort]["dec_recall"] - r["full_hard_support_pools"]["dec_recall"])
        for r in rows])
    print(cohort, "REC/DEC noise change (pp)", jitter, "DEC soft-hard absolute difference (pp)", shift)
PY
```

## 7. Complete RIQL/RDT and action repair

Install the official source and policy-evaluation environment using
[environment setup](ENVIRONMENT.md). Then prepare complete-trajectory data
and run the serial job queue:

```bash
python experiments/algorithms/prepare.py \
  --data-dir data_full \
  --out runs/additional/complete_algorithms
python experiments/algorithms/run_queue.py \
  --prepared runs/additional/complete_algorithms \
  --official-root third_party/RobustDecisionTransformer --threads 4
python experiments/algorithms/summarize.py \
  --prepared runs/additional/complete_algorithms
```

The preparation retains a complete-trajectory prefix ending at or below 100k
original tokens. RDT uses complete sequences; the RIQL adapter removes timeout
transitions and preserves original successors. Both use three paired training
seeds (20261201–20261203), two placement arms, 12% Gaussian action corruption
with one action-SD strength, and clipping to [-1,1].

| Setting | Complete RDT | Complete RIQL |
|---|---|---|
| Updates | 100,000 | 1,000,000 |
| Batch size | 64 | 256 |
| Architecture | context 20, embedding 128, 3 layers, 1 head | 5 critics; official value and deterministic actor |
| Intervention | action Gaussian weighting; repair on/off | official task-specific Huber attenuation |
| Repair | after step 50,000, frequency 1, thresholds (6,0) | none |
| Fixed task parameters | WMSE (1,1); reward scale .001 | Hopper sigma .1/quantile .25; Walker sigma .5/quantile .10 |
| Primary evaluation steps | 80k, 85k, 90k, 95k, 100k | 800k, 850k, 900k, 950k, 1M |

Each evaluation uses ten episodes. The matrix contains 24 RDT runs, 12 RIQL
runs, and four first-seed clean sanity runs. `--algorithm rdt` or
`--algorithm riql` limits the queue to one family. Rerunning the queue checks
completed outputs and resumes supported unfinished runs. Its final
`SUMMARY.json` should report `completed_valid_runs == 40` and `all_complete`.

`all_runs.csv` stores per-seed return, REC/DEC attenuation, and repair error;
`policy_summary.csv` summarizes returns; `paired_repair_effects.csv` and
`paired_repair_summary.csv` contain the repair-on minus repair-off comparisons.
Keep the original cohort labels when measuring post-repair error.
The original `scripts/run_rdt_gaussian_response_audit.py` is a separate
50,000-update component experiment with repair disabled. Its settings remain
in `config/protocol.json`; they do not configure this complete-algorithm runner.

## 8. Computational cost

Run on an idle Linux host with at least eight available CPU cores and a CUDA
GPU. Use the full Hopper source file, containing at least one million distinct
rows. Subsets are nested samples without row duplication.

```bash
python experiments/support_truth/run_runtime_scaling.py \
  --source data_full/hopper-medium-v2.hdf5 \
  --out runs/additional/runtime_scaling --device cuda
python experiments/support_truth/run_runtime_scaling.py \
  --out runs/additional/runtime_scaling --summarize-only
```

Defaults are 100k/300k/1M rows, four/eight CPU cores, and three repetitions. Each
raw-pooled, same-score-pooled, and full-audit pipeline runs in a new process,
with a separate complete-score-cache measurement: 108 measurements in total.
`--prepare-only` creates the common fixtures without timing the pipelines.

`summary.json` contains medians/minima/maxima grouped by size, CPU count, mode,
and cache status. Use `wall_including_io_seconds` for elapsed seconds and
`peak_rss_sampled_bytes`/`peak_cuda_allocated_bytes` divided by `1024**3` for GiB.
The complete run contains 108 measurements. The cached-audit
column uses mode `audit` with `cached == true`. Process startup, CUDA warmup,
common fixture construction, and cache writing are outside the measured
pipelines; operating-system file caches remain enabled. Timings depend on the
host; the recorded hardware was one NVIDIA GeForce RTX 4090.
