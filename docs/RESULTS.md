# Aggregate experiment results

Run these Bash commands from the repository root. They read the packaged JSON
records under `results/`.

```bash
mkdir -p results
```

## Aggregate the run records

```bash
python scripts/analyze_reward_controls.py results/raw/reward_controls \
  --out results/reward_control_aggregate.json
python scripts/analyze_alternative_support_control.py results/raw/behavior_nll \
  --out results/behavior_nll_aggregate_rebuilt.json
```

The first command aggregates the 99 diagnostic records in the packaged reward
control directory. The second aggregates the 54 behavior-likelihood records.
Keep their filenames and directory contents together: the aggregators use the
encoded task, corruption, placement, and detector-seed identifiers.

## Operating-point and calibration summaries

```bash
mkdir -p runs/summaries
python scripts/analyze_operating_frontiers.py results/raw/shared_calibration \
  --paired-calibration --score armwise_conditional --out runs/summaries/reward_frontiers.json
python scripts/analyze_operating_frontiers.py results/raw/action_frontier \
  --score conditional_action_nll_response --out runs/summaries/action_frontiers.json
python scripts/analyze_operating_frontiers.py results/raw/observed_support_action \
  --score conditional_action_nll_response --out runs/summaries/observed_action_frontiers.json
python scripts/analyze_shared_calibration.py results/raw/shared_calibration \
  --out runs/summaries/calibration.json
python scripts/analyze_rdt_gaussian_audits.py \
  --input-dir results/raw/rdt_gaussian --out runs/summaries/rdt.json
python scripts/build_absolute_arm_summary.py \
  --shared results/raw/shared_calibration --action results/raw/action_frontier \
  --out runs/summaries/absolute_rates.json
```

The reward command reads the per-arm operating points from the paired calibration
records. The frontier summaries average detector fits within each task/corruption-seed
pair and report paired differences with cluster-bootstrap intervals. The
calibration summary groups results by score calibration; `absolute_rates.json`
gives the dense and random arms separately. To summarize a new experiment,
replace each input directory with the corresponding run directory.

## Bellman learning probes

Run the checkpoint extraction in [REPRODUCE.md](REPRODUCE.md) for each task,
then summarize the probe outputs:

```bash
python scripts/summarize_learning_probes.py runs/bellman \
  --out runs/summaries/learning_probes.json
```

The command computes percentage changes in leverage and clean-target MSE from
per-replicate probe rows. Set the input directory to `results/raw/theory` to
summarize the included probe records.

## Synthetic theory experiments

```bash
python -m theory.experiments.run_theory_checks
python -m theory.experiments.run_local_bridge_grid
```

These commands generate their inputs and write JSON summaries under
`theory/results/`. The Bellman grid also writes per-cell CSV results.

For new experiment runs and their inputs, follow [REPRODUCE.md](REPRODUCE.md)
and [ADDITIONAL_EXPERIMENTS.md](ADDITIONAL_EXPERIMENTS.md).
