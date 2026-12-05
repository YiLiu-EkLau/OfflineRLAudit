# Frozen-Support Audit

Audit intervention scores on offline reinforcement learning data and reproduce the experiments in *Beyond Pooled Corruption Scores: A Frozen-Support Audit for Offline Reinforcement Learning*.

**Yi Liu**  
University of Science and Technology of China  
Email: [scnuliuyi@mail.ustc.edu.cn](mailto:scnuliuyi@mail.ustc.edu.cn)

## Install

Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -e .
```

The score-auditing API uses NumPy and runs on a CPU. For model training and
experiment reproduction, follow [environment setup](docs/ENVIRONMENT.md).

## Audit your own scores

Run a small example:

```bash
python examples/audit_scores.py --demo --out runs/demo_audit.json
```

For your data, save aligned one-dimensional arrays in `scores.npz`:

| Array | Contents |
|---|---|
| `score` | Intervention scores; larger values select a sample first. |
| `is_rare` | Boolean membership in the rare-support group. |
| `is_dense` | Boolean membership in the dense-support group. |
| `is_corrupt` | Known corruption labels; `True` means corrupted. |
| `support_score` (optional) | Frozen support coordinate for caliper matching. |

Keep support and group membership fixed across the methods being compared.

```bash
python examples/audit_scores.py --input scores.npz --out runs/my_audit.json
```

To call the audit from Python:

```python
import numpy as np
from score_iql_bench.api import detector_report

with np.load("scores.npz", allow_pickle=False) as data:
    report = detector_report(
        scores={"my_model": data["score"]},
        is_rare=data["is_rare"],
        is_dense=data["is_dense"],
        is_corrupt=data["is_corrupt"],
    )

audit = report["my_model"]["operating_audit"]
print(audit["budget_frontier"]["0.12"])
print(audit["fixed_rare_clean_fir"]["0.10"])
```

These outputs report rare-clean false-intervention rate and dense-corrupt recall at a 12% budget, and dense-corrupt recall at a 10% rare-clean false-intervention rate. [API examples](docs/AUDIT_API.md) cover input preparation, support construction, matching, and other operating points.

## Reproduce the experiments

Follow the commands in each guide from the repository root using Bash.

| Workflow | Guide | Outputs |
|---|---|---|
| Download and prepare D4RL data | [Datasets](docs/DATASETS.md) | `data_full/`, `data/` |
| Reward/action corruption, calibration, RIQL/RDT responses, Bellman probes | [Main experiments](docs/REPRODUCE.md) | `runs/` |
| Support/cutoff sweeps, known support, replay/Maze, soft cohorts, complete algorithms, timing | [Additional experiments](docs/ADDITIONAL_EXPERIMENTS.md) | `runs/additional/` |
| Aggregate experiment results | [Results](docs/RESULTS.md) | JSON summaries, CSV |

The package includes run records and reference summaries in `results/`. [Results](results/README.md) describes their contents; the result guide gives aggregation commands. Training commands, seeds, and output fields are given in the experiment guides.

## Citation and license

[Citation metadata](CITATION.cff) | [MIT License](LICENSE) | [External software and licenses](docs/ENVIRONMENT.md#external-software-and-licenses)
