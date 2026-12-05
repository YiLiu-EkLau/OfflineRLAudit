"""Audit one-step compatibility between an exported D4RL dataset and Gymnasium MuJoCo.

The D4RL HDF5 files include simulator qpos/qvel.  We restore those states in a
local Gymnasium environment, apply the recorded action, and compare the
resulting transition with the recorded next observation, reward, and terminal.
It reports one-step simulator agreement with the exported transitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np


def error_summary(actual: np.ndarray, expected: np.ndarray) -> dict:
    error = np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    absolute_error = np.abs(error)
    expected_std = float(np.std(np.asarray(expected, dtype=np.float64)))
    return {
        "mae": float(np.mean(absolute_error)),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "max_abs": float(np.max(absolute_error)),
        "p95_abs": float(np.quantile(absolute_error, 0.95)),
        "p99_abs": float(np.quantile(absolute_error, 0.99)),
        "bias": float(np.mean(error)),
        "expected_std": expected_std,
        "relative_rmse": (
            float(np.sqrt(np.mean(np.square(error))) / expected_std)
            if expected_std > 0
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-hdf5", type=Path, required=True)
    parser.add_argument("--env", required=True)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    with h5py.File(args.dataset_hdf5, "r") as dataset:
        required = [
            "actions",
            "observations",
            "next_observations",
            "rewards",
            "terminals",
            "infos/qpos",
            "infos/qvel",
        ]
        missing = [key for key in required if key not in dataset]
        if missing:
            raise KeyError(f"Dataset is missing required fields: {missing}")

        size = int(dataset["actions"].shape[0])
        valid = np.arange(size)
        if "timeouts" in dataset:
            valid = valid[np.asarray(dataset["timeouts"][:], dtype=bool) == 0]
        count = min(args.num_samples, valid.size)
        indices = np.sort(rng.choice(valid, size=count, replace=False))

        actions = np.asarray(dataset["actions"][indices])
        observations = np.asarray(dataset["observations"][indices])
        next_observations = np.asarray(dataset["next_observations"][indices])
        rewards = np.asarray(dataset["rewards"][indices]).reshape(-1)
        terminals = np.asarray(dataset["terminals"][indices], dtype=bool).reshape(-1)
        qpos = np.asarray(dataset["infos/qpos"][indices])
        qvel = np.asarray(dataset["infos/qvel"][indices])

    env = gym.make(args.env)
    env.reset(seed=args.seed)
    restored_observations = []
    replay_observations = []
    replay_rewards = []
    replay_terminals = []
    for state_qpos, state_qvel, action in zip(qpos, qvel, actions):
        env.unwrapped.set_state(state_qpos, state_qvel)
        restored_observations.append(env.unwrapped._get_obs())
        observation, reward, terminated, _, _ = env.step(action)
        replay_observations.append(observation)
        replay_rewards.append(reward)
        replay_terminals.append(terminated)
    env.close()

    restored_observations = np.asarray(restored_observations)
    replay_observations = np.asarray(replay_observations)
    replay_rewards = np.asarray(replay_rewards)
    replay_terminals = np.asarray(replay_terminals, dtype=bool)

    observation_error = replay_observations - next_observations
    reward_correlation = float(np.corrcoef(replay_rewards, rewards)[0, 1])
    terminal_disagreement = replay_terminals != terminals
    terminal_positive = terminals
    terminal_negative = ~terminals
    report = {
        "dataset_hdf5": str(args.dataset_hdf5),
        "env": args.env,
        "seed": args.seed,
        "num_samples": int(count),
        "state_restoration": error_summary(restored_observations, observations),
        "observation": {
            **error_summary(replay_observations, next_observations),
            "per_dimension_rmse": np.sqrt(np.mean(np.square(observation_error), axis=0)).tolist(),
        },
        "reward": {
            **error_summary(replay_rewards, rewards),
            "correlation": reward_correlation,
        },
        "terminal": {
            "accuracy": float(np.mean(~terminal_disagreement)),
            "disagreement_rate": float(np.mean(terminal_disagreement)),
            "false_positive_rate": (
                float(np.mean(replay_terminals[terminal_negative]))
                if np.any(terminal_negative)
                else None
            ),
            "false_negative_rate": (
                float(np.mean(~replay_terminals[terminal_positive]))
                if np.any(terminal_positive)
                else None
            ),
            "dataset_positive_count": int(np.sum(terminal_positive)),
            "replay_positive_count": int(np.sum(replay_terminals)),
        },
    }

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
