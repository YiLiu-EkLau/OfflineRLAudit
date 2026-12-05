# Environment setup

The score-auditing API needs only the [README installation](../README.md).
For experiments, run the following from the repository root in Bash:

```bash
conda env create -f environment.yml
conda activate frozen-support-audit
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e .
```

For CPU experiments, replace `cu128` with `cpu` and use `--device cpu` on runners
that provide this option. The full training and timing configurations use CUDA.

## Software and hardware

| Experiments | Recorded environment |
|---|---|
| Main experiments | Ubuntu 20.04; Python 3.11.15; PyTorch 2.7.1; CUDA 12.8; NVIDIA GeForce RTX 4090 |
| Known-support distributions | Linux 5.15; Python 3.11.17; NumPy 1.26.4 |
| Computational cost | Linux 5.15; Python 3.11.17; NumPy 1.26.4; SciPy 1.15.3; PyTorch 2.7.1; CUDA 12.8; RTX 4090; four/eight CPU cores |

Saved-score audits and aggregation run on a CPU. For training, select a device
with `--device`. Computational-cost measurements use Linux CPU affinity and a
CUDA GPU.

## Policy-evaluation environments

Policy evaluation uses Gym 0.23.1, mujoco-py 2.1.2.14, Cython 0.29.37, and
MuJoCo 2.1.0. Clone D4RL with the [dataset commands](DATASETS.md).

Install the Linux build dependencies and MuJoCo 2.1.0 following the
[mujoco-py instructions](https://github.com/openai/mujoco-py#install-mujoco), then
set the installation path and install the Python packages:

```bash
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_FORCE_CPU=1
export MUJOCO_GL=osmesa
python -m pip install "numpy<2" "Cython==0.29.37" "gym==0.23.1" "mujoco-py==2.1.2.14"
python -m pip install -e third_party/D4RL
python -c "import gym, d4rl, d4rl.gym_mujoco; env=gym.make('hopper-medium-v2'); env.reset(); env.close()"
```

The last command initializes and closes a Hopper environment. Replay/Maze
array diagnostics run directly on HDF5 files.

## Official RDT and RIQL implementations

Clone the official implementation at the version used by the runners:

```bash
git clone https://github.com/jiawei415/RobustDecisionTransformer.git third_party/RobustDecisionTransformer
git -C third_party/RobustDecisionTransformer checkout 865fb60632153ed7d8a49e7941b675f026480006
```

The complete-algorithm runners load `RDT.py`, `algos/RIQL.py`, and their network
utilities from this checkout. Pass its location with `--official-root`.
The base requirements and policy-evaluation environment above provide their
runtime dependencies.

| Runner | Training configuration |
|---|---|
| `scripts/run_npz_riql.py` | Local RIQL implementation used for the response experiment; 1,000,000 updates |
| `scripts/run_rdt_gaussian_response_audit.py` | Official RDT architecture; Gaussian-component experiment; 50,000 updates; repair disabled |
| `experiments/algorithms/` | Official RDT, 100,000 updates with repair on/off; official RIQL, 1,000,000 updates |

Use the commands and task parameters in the [main](REPRODUCE.md) and
[additional](ADDITIONAL_EXPERIMENTS.md) experiment guides.

## External software and licenses

The audit and integration code is released under the [MIT License](../LICENSE).
External software and datasets retain the licenses supplied by their authors:

- [D4RL](https://github.com/Farama-Foundation/D4RL)
- [Robust Decision Transformer](https://github.com/jiawei415/RobustDecisionTransformer)
- [Gym](https://github.com/openai/gym)
- [mujoco-py](https://github.com/openai/mujoco-py) and [MuJoCo](https://github.com/google-deepmind/mujoco)
