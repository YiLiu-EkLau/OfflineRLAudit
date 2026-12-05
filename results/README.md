# Experiment results

Use [Result summaries](../docs/RESULTS.md) to aggregate the supplied records,
and [Main experiments](../docs/REPRODUCE.md) or
[Additional experiments](../docs/ADDITIONAL_EXPERIMENTS.md) to generate new runs.

| Location | Contents |
|---|---|
| `raw/reward_controls`, `raw/behavior_nll` | Reward-placement diagnostics with projected-neighbor and behavior-likelihood support |
| `raw/action_frontier`, `raw/observed_support_action` | Action-placement diagnostics and matching on refitted support |
| `raw/shared_calibration`, `raw/rdt_gaussian` | Paired calibration runs and RDT response measurements |
| `riql`, `weighted_iql`, `strict_reward_matching` | Per-run suppression, policy training, and matching results |
| `raw/theory` | Checkpoint Bellman probe records |
| Top-level JSON files | Aggregated results and rounded reference tables |

Use the dataset and training commands in the reproduction guides to generate
inputs and checkpoints. Summarization commands read per-run records and write
aggregate JSON or CSV files.
