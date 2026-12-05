# Run the experiments

Run the Bash commands below from the repository root after the [experiment environment setup](ENVIRONMENT.md). Place the downloaded D4RL HDF5 files in `data_full/`.
Use [environment setup](ENVIRONMENT.md) to install legacy Gym, MuJoCo, D4RL, and
the official RDT source before the policy-evaluation and RDT commands.

[config/protocol.json](../config/protocol.json) lists the diagnostic settings.
The complete RDT/RIQL adapters and additional datasets have their own commands in
[ADDITIONAL_EXPERIMENTS.md](ADDITIONAL_EXPERIMENTS.md). Aggregate numerical results with
[RESULTS.md](RESULTS.md).

## Reward placement and shared calibration

Use `task=halfcheetah`, `hopper`, or `walker2d`; use `cseed=2026`, `2027`, and
`2028`, and detector-fit seeds `dseed=0`, `1`, and `2`. Keep perturbation seed
`9001` fixed across the paired placement arms. The example below runs one task,
one corruption realization, and one detector fit.

```bash
task=hopper
cseed=2026
dseed=0
mkdir -p data runs/reward runs/shared_calibration

python scripts/export_d4rl_hdf5_npz.py \
  --hdf5 "data_full/${task}-medium-v2.hdf5" \
  --out "data/${task}_100k.npz" --max-n 100000

for placement in dense_support random_global; do
  stem="${task}_100k_${placement}_symmetric_shift_0p1_c${cseed}_p${cseed}_u9001"
  python scripts/prepare_npz_support_corruption.py \
    --input "data/${task}_100k.npz" \
    --out "data/${stem}.npz" --labels-out "data/${stem}_labels.npz" \
    --rare-frac .08 --dense-corrupt-frac .12 \
    --rare-support-q .55 --dense-support-q .75 \
    --action-corruption none --reward-corruption symmetric_shift \
    --reward-boost .1 --reward-noise .05 --support-k 20 \
    --seed "$cseed" --placement-seed "$cseed" --perturbation-seed 9001 \
    --corruption-selection "$placement"
  python scripts/run_npz_diagnostics.py \
    --dataset "data/${stem}.npz" --labels "data/${stem}_labels.npz" \
    --out "runs/reward/${stem}_diag_s${dseed}.json" \
    --folds 3 --detector-epochs 10 --bins 10 --knn-k 20 \
    --support-match-caliper .02 --observed-support-estimator design \
    --match-support-source design --seed "$dseed" --device cuda
done

dense="${task}_100k_dense_support_symmetric_shift_0p1_c${cseed}_p${cseed}_u9001"
random="${task}_100k_random_global_symmetric_shift_0p1_c${cseed}_p${cseed}_u9001"
python scripts/run_shared_calibration_pair.py \
  --clean "data/${task}_100k.npz" \
  --dense-data "data/${dense}.npz" --dense-labels "data/${dense}_labels.npz" \
  --random-data "data/${random}.npz" --random-labels "data/${random}_labels.npz" \
  --out "runs/shared_calibration/${task}_c${cseed}_s${dseed}.json" \
  --folds 3 --epochs 10 --bins 10 --caliper .0025 \
  --seed "$dseed" --device cuda
```

Repeat the diagnostic and calibration calls for all three detector seeds. Average
those three fits within each task/corruption-seed unit before computing paired
placement differences. The constructor writes the corrupted NPZ and its aligned
label NPZ; the diagnostic and calibration scripts write JSON reports.

The diagnostic report includes budget values `0.01`, `0.03`, `0.05`, `0.08`,
`0.10`, `0.12`, `0.15`, `0.20`, `0.25`, and `0.30`, and fixed rare-clean FIR
values `0.05`, `0.10`, `0.20`, and `0.25`. Read them under each score's
`operating_audit`, as described in [AUDIT_API.md](AUDIT_API.md).

## Action placement and support controls

Use the same `task`, `cseed`, and `dseed` variables and the exported 100,000-row
batch. Prepare both placement arms with local action permutation:

```bash
mkdir -p runs/action
for placement in dense_support random_global; do
  stem="${task}_100k_${placement}_local_action_permute_c${cseed}_p${cseed}_u9001"
  python scripts/prepare_npz_support_corruption.py \
    --input "data/${task}_100k.npz" \
    --out "data/${stem}.npz" --labels-out "data/${stem}_labels.npz" \
    --rare-frac .08 --dense-corrupt-frac .12 \
    --rare-support-q .55 --dense-support-q .75 --support-k 20 \
    --reward-corruption none --action-corruption local_permute \
    --action-flip .15 --action-noise 0 --local-action-neighbors 32 \
    --seed "$cseed" --placement-seed "$cseed" --perturbation-seed 9001 \
    --corruption-selection "$placement"
  python scripts/run_npz_diagnostics.py \
    --dataset "data/${stem}.npz" --labels "data/${stem}_labels.npz" \
    --out "runs/action/${stem}_diag_s${dseed}.json" \
    --folds 3 --detector-epochs 10 --bins 10 --knn-k 20 \
    --include-action-response --observed-support-estimator knn \
    --match-support-source design --support-match-caliper .02 \
    --seed "$dseed" --device cuda
done

python scripts/sweep_action_preservation.py \
  --clean "data/${task}_100k.npz" \
  --reference-labels "data/${task}_100k_dense_support_local_action_permute_c${cseed}_p${cseed}_u9001_labels.npz" \
  --out "runs/action/${task}_preservation_c${cseed}.json" \
  --alphas .05 .10 .20 .30 .50 --noise 0 --seed "$cseed"
```

For observed-support rematching, rerun the action diagnostics with
`--match-support-source observed` and a distinct output name. For strict matching,
use `--support-match-caliper .0025`.

To create the alternative support input:

```bash
python scripts/compute_crossfit_behavior_support.py \
  --input "data/${task}_100k.npz" \
  --out "data/${task}_100k_behavior_support.npz" \
  --folds 3 --epochs 10 --seed 270720 --device cuda
```

Pass `--support-score-npz "data/${task}_100k_behavior_support.npz"` to both reward
constructors. Give those datasets, labels, and diagnostic outputs distinct names.
Use `--observed-support-estimator design --match-support-source design` in their
diagnostic calls, with the same three placement and three detector seeds.

## Full-dataset policy inputs

RIQL, weighted IQL, and checkpoint Bellman extraction use the complete
medium-v2 dataset. Export it and create the full-dataset reward-corruption input:

```bash
task=hopper
python scripts/export_d4rl_hdf5_npz.py \
  --hdf5 "data_full/${task}-medium-v2.hdf5" --out "data/${task}_full.npz"
python scripts/prepare_npz_support_corruption.py \
  --input "data/${task}_full.npz" \
  --out "data/${task}_full_symshift0p1.npz" \
  --labels-out "data/${task}_full_symshift0p1_labels.npz" \
  --rare-frac .08 --dense-corrupt-frac .12 \
  --rare-support-q .55 --dense-support-q .75 --support-k 20 \
  --action-corruption none --reward-corruption symmetric_shift \
  --reward-boost .1 --reward-noise .05 \
  --corruption-selection dense_support --seed 2026
```

This full-dataset preparation uses the single continuous RNG stream seeded by
`2026`. Keep the constructor's placement and perturbation seed arguments unset
for this command. The earlier paired 100,000-row diagnostics use the explicit
split seeds shown in their commands.

For environment evaluation, set the task and its normalization reference values:

| `task` | `--legacy-env` | `--ref-min-score` | `--ref-max-score` |
| --- | --- | ---: | ---: |
| `halfcheetah` | `halfcheetah-medium-v2` | -280.178953 | 12135.0 |
| `hopper` | `hopper-medium-v2` | -20.272305 | 3234.3 |
| `walker2d` | `walker2d-medium-v2` | 1.629008 | 4592.3 |

The following commands use Hopper and training seed `0`. Repeat policy training
with seeds `1` and `2`, retaining separate checkpoint and result paths.

## RIQL training and response extraction

```bash
task=hopper
seed=0
ref_min=-20.272305
ref_max=3234.3
mkdir -p runs/riql runs/checkpoints

python scripts/run_npz_riql.py \
  --dataset "data/${task}_full_symshift0p1.npz" \
  --out "runs/riql/${task}_corrupt_s${seed}.json" \
  --legacy-env "${task}-medium-v2" \
  --steps 1000000 --batch-size 256 --eval-interval 100000 --eval-episodes 10 \
  --expectile .7 --beta 3 --quantile .25 --huber-sigma 1 --num-critics 5 \
  --normalize-locomotion-rewards --ref-min-score "$ref_min" --ref-max-score "$ref_max" \
  --checkpoint "runs/checkpoints/${task}_riql_corrupt_s${seed}.pt" \
  --checkpoint-interval 100000 --seed "$seed" --device cuda

python scripts/run_riql_internal_response_audit.py \
  --dataset "data/${task}_full_symshift0p1.npz" \
  --labels "data/${task}_full_symshift0p1_labels.npz" \
  --checkpoint "runs/checkpoints/${task}_riql_corrupt_s${seed}.pt" \
  --out "runs/riql/${task}_internal_s${seed}.json" \
  --scores-out "runs/riql/${task}_internal_s${seed}_scores.npz" \
  --batch-size 8192 --discount .99 --huber-sigma 1 \
  --actor-beta 3 --actor-max-weight 100 --quantile .25 \
  --support-match-caliper .02 --max-n 0 --seed 270720 --device cuda
```

Training writes the final checkpoint and evaluation JSON. Extraction reads that
completed checkpoint and writes a metric JSON plus optional per-sample score NPZ.
Use the same corrupted dataset and aligned labels in both steps. The extraction
loader applies the same observation and locomotion-reward normalization as the
training command above. RIQL uses Adam at `3e-4`, discount `0.99`, target update
coefficient `0.005`, and actor weight cap `100`.

For a clean RIQL training run, use `data/${task}_full.npz` as `--dataset` and
separate `clean` checkpoint and output names. To resume a training run, pass
`--resume-from` with its checkpoint and keep `--steps 1000000`.

## RDT Gaussian-component training and extraction

Use the 100,000-row dense-placement action dataset created above. Install the
official source at `third_party/RobustDecisionTransformer` using
[environment setup](ENVIRONMENT.md).

```bash
task=hopper
cseed=2026
mkdir -p runs/rdt_gaussian
python scripts/run_rdt_gaussian_response_audit.py \
  --dataset "data/${task}_100k_dense_support_local_action_permute_c${cseed}_p${cseed}_u9001.npz" \
  --labels "data/${task}_100k_dense_support_local_action_permute_c${cseed}_p${cseed}_u9001_labels.npz" \
  --official-root third_party/RobustDecisionTransformer \
  --out "runs/rdt_gaussian/${task}_c${cseed}_seed0.json" \
  --steps 50000 --audit-steps 10000 25000 50000 \
  --batch-size 64 --audit-batch-size 256 --seq-len 20 \
  --reward-scale .001 --action-coef 1 --reward-coef 1 --seed 0 --device cuda
```

Repeat for all three tasks and corruption seeds `2026`, `2027`, and `2028`,
keeping model seed `0`. The runner trains and extracts action/reward attenuation
at the specified steps into the JSON `checkpoints` field. Its model uses embedding
dimension `128`, three layers, one attention head, and attention/residual/embedding
dropout `0`/`0.1`/`0.2`. Optimization uses AdamW with learning rate and weight decay
`1e-4`, 10,000 warmup updates, and gradient clipping `0.25`. This component run
has iterative repair disabled. Full RDT training with repair settings is described
in [ADDITIONAL_EXPERIMENTS.md](ADDITIONAL_EXPERIMENTS.md).

## Weighted IQL and checkpoint Bellman extraction

Use the full-dataset inputs and the task-specific environment reference values:

```bash
task=hopper
seed=0
ref_min=-20.272305
ref_max=3234.3
mkdir -p runs/weighted_iql runs/bellman
python scripts/run_npz_weighted_iql.py \
  --dataset "data/${task}_full_symshift0p1.npz" \
  --labels "data/${task}_full_symshift0p1_labels.npz" \
  --out "runs/weighted_iql/${task}_s${seed}.json" \
  --methods iql residual_only_both score_cond_both oracle_drop_both \
  --steps 1000000 --batch-size 256 \
  --detector-epochs 20 --folds 3 --knn-k 20 --bins 10 \
  --support-features state_action --context pca --context-bins 4 \
  --min-context-bin 24 --hybrid-alpha .5 \
  --eval-interval 100000 --eval-episodes 10 --legacy-env "${task}-medium-v2" \
  --normalize-locomotion-rewards --ref-min-score "$ref_min" --ref-max-score "$ref_max" \
  --checkpoint-dir "runs/checkpoints/${task}_weighted_s${seed}" \
  --checkpoint-interval 100000 --seed "$seed" --device cuda

python scripts/run_checkpoint_theory_audit.py \
  --dataset "data/${task}_full_symshift0p1.npz" \
  --labels "data/${task}_full_symshift0p1_labels.npz" \
  --checkpoint "runs/checkpoints/${task}_weighted_s${seed}/iql.pt" \
  --out "runs/bellman/${task}_s${seed}.json" \
  --batch-size 8192 --discount .99 --seed 270719 \
  --replicates 3 --eval-fraction .2 --device cuda
```

Weighted IQL writes one `.pt` checkpoint per method and a JSON containing weight,
loss, evaluation, and policy-proxy records. Its fixed optimizer settings are Adam
at `3e-4`, discount `0.99`, target update coefficient `0.005`, expectile `0.7`,
actor coefficient `3`, and actor weight cap `100`. Add `--resume` with the same
checkpoint directory and total step count to continue interrupted training.

Run weighted IQL for each task and training seed `0`, `1`, and `2`. For Bellman
extraction, use the completed `iql.pt` checkpoint from training seed `0` for each
task. Extraction reads `rewards_clean` saved by the constructor, uses all rows,
and writes split sizes and metrics to JSON.

## Result summaries

Use [RESULTS.md](RESULTS.md) to aggregate the run records. The metric and matching tests can be run with:

```bash
python -m pytest theory/tests score_iql_bench/tests -q
```
