# Download and prepare data

Run these commands from the repository root. The download script reads dataset URLs from the official D4RL source and saves HDF5 files in `data_full/`.

```bash
git clone https://github.com/Farama-Foundation/D4RL.git third_party/D4RL
git -C third_party/D4RL checkout 71a9549f2091accff93eeff68f1f3ab2c0e0a288
python scripts/download_d4rl.py
```

This downloads the three medium-v2 locomotion datasets, Walker2d medium-replay-v2, and Maze2D umaze-v1 with sparse and dense rewards. Existing files are reused. For a subset, add, for example, `--datasets hopper-medium-v2 walker2d-medium-v2`. Downloading and auditing arrays require only the source checkout; policy evaluation uses the [environment installation](ENVIRONMENT.md).

## Export the locomotion inputs

The main placement diagnostics use the first 100,000 transitions:

```bash
for task in hopper halfcheetah walker2d; do
  python scripts/export_d4rl_hdf5_npz.py \
    --hdf5 "data_full/${task}-medium-v2.hdf5" \
    --out "data/${task}_100k.npz" --max-n 100000
done
```

The converter keeps `observations`, `actions`, `rewards`, `next_observations`, `terminals`, and `timeouts` in their original order. All six arrays must be present in the source file. Omit `--max-n` to export a full dataset.

[Main experiments](REPRODUCE.md) give corruption and training commands. [Additional experiments](ADDITIONAL_EXPERIMENTS.md) give input paths for their score caches, full-trajectory training, and replay/Maze diagnostics.
