from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from score_iql_bench.detectors import knn_support_score


@dataclass
class CorruptionLabels:
    is_rare: np.ndarray
    is_dense: np.ndarray
    is_corrupt: np.ndarray
    support_score: np.ndarray
    support_estimator: str
    support_feature_mode: str
    support_k: int
    rare_support_q: float
    dense_support_q: float
    corruption_seed: int
    placement_seed: int
    perturbation_seed: int


def load_npz_dict(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as raw:
        return {key: raw[key] for key in raw.files}


def save_npz_dict(path: str, data: Dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **data)


def make_support_corruption(
    data: Dict[str, np.ndarray],
    rare_frac: float = 0.05,
    dense_corrupt_frac: float = 0.12,
    rare_support_q: float = 0.75,
    dense_support_q: float = 0.55,
    action_flip: float = 1.0,
    action_corruption: str = "local_permute",
    local_action_neighbors: int = 32,
    action_noise: float = 0.03,
    reward_boost: float = 2.0,
    reward_noise: float = 0.05,
    reward_corruption: str = "quantile_gaussian",
    corruption_selection: str = "dense_support",
    support_k: int = 20,
    support_feature_mode: str = "state_action",
    seed: int = 0,
    placement_seed: int = None,
    perturbation_seed: int = None,
    precomputed_support: np.ndarray = None,
    support_estimator: str = "projected_knn",
) -> Tuple[Dict[str, np.ndarray], CorruptionLabels]:
    if action_corruption not in {"flip", "local_permute", "none"}:
        raise ValueError("action_corruption must be one of: flip, local_permute, none")
    if corruption_selection not in {"dense_support", "random_global", "random_trajectory"}:
        raise ValueError(
            "corruption_selection must be one of: dense_support, random_global, random_trajectory"
        )
    if reward_corruption not in {
        "quantile_gaussian",
        "additive_shift",
        "symmetric_shift",
        "uniform_replacement",
        "none",
    }:
        raise ValueError(
            "reward_corruption must be one of: quantile_gaussian, additive_shift, "
            "symmetric_shift, uniform_replacement, none"
        )
    # Preserve the exact legacy RNG stream unless either split seed is
    # requested. Split streams allow dense-support and random-placement
    # controls to reuse the same perturbation sequence while changing only
    # which tuples receive it.
    split_rng = placement_seed is not None or perturbation_seed is not None
    rng = np.random.default_rng(seed)
    placement_seed_value = seed if placement_seed is None else int(placement_seed)
    perturbation_seed_value = seed if perturbation_seed is None else int(perturbation_seed)
    placement_rng = np.random.default_rng(placement_seed_value) if split_rng else rng
    perturbation_rng = np.random.default_rng(perturbation_seed_value) if split_rng else rng
    out = {key: value.copy() for key, value in data.items()}
    observations = out["observations"].astype(np.float32)
    actions = out["actions"].astype(np.float32)
    rewards = out["rewards"].astype(np.float32)
    n = len(observations)
    if precomputed_support is not None:
        support = np.asarray(precomputed_support, dtype=np.float32)
        if support.shape != (n,) or not np.isfinite(support).all():
            raise ValueError("precomputed_support must be a finite vector aligned with data")
        support_feature_mode = "precomputed"
    else:
        if support_feature_mode == "state_action":
            features = np.concatenate([observations, actions], axis=1)
        elif support_feature_mode == "state":
            features = observations
        elif support_feature_mode == "action":
            features = actions
        else:
            raise ValueError("support_feature_mode must be state_action, state, or action")
        support = knn_support_score(features, k=min(support_k, max(1, len(features) - 2)))

    rare_n = max(1, int(rare_frac * n))
    corrupt_n = max(1, int(dense_corrupt_frac * n))
    rare_pool = np.flatnonzero(support >= np.quantile(support, rare_support_q))
    dense_pool = np.flatnonzero(support <= np.quantile(support, dense_support_q))
    if len(rare_pool) < rare_n:
        rare_pool = np.argsort(support)[-rare_n:]
    if len(dense_pool) < corrupt_n:
        dense_pool = np.argsort(support)[:corrupt_n]

    if corruption_selection == "random_trajectory":
        boundaries = np.asarray(out.get("terminals", np.zeros(n)), dtype=bool) | np.asarray(
            out.get("timeouts", np.zeros(n)), dtype=bool
        )
        trajectory_id = np.cumsum(np.r_[False, boundaries[:-1]])
        trajectories = np.unique(trajectory_id)
        placement_rng.shuffle(trajectories)
        selected = []
        selected_n = 0
        for trajectory in trajectories:
            idx = np.flatnonzero(trajectory_id == trajectory)
            if selected and abs(selected_n - corrupt_n) <= abs(selected_n + len(idx) - corrupt_n):
                break
            selected.append(idx)
            selected_n += len(idx)
            if selected_n >= corrupt_n:
                break
        corrupt_idx = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
        rare_candidates = np.setdiff1d(rare_pool, corrupt_idx, assume_unique=False)
        if len(rare_candidates) < rare_n:
            rare_candidates = np.setdiff1d(np.arange(n), corrupt_idx, assume_unique=False)
        rare_idx = placement_rng.choice(
            rare_candidates, size=min(rare_n, len(rare_candidates)), replace=False
        )
    elif corruption_selection == "random_global":
        corrupt_idx = placement_rng.choice(n, size=min(corrupt_n, n), replace=False)
        rare_candidates = np.setdiff1d(rare_pool, corrupt_idx, assume_unique=False)
        if len(rare_candidates) < rare_n:
            rare_candidates = np.setdiff1d(np.arange(n), corrupt_idx, assume_unique=False)
        rare_idx = placement_rng.choice(rare_candidates, size=min(rare_n, len(rare_candidates)), replace=False)
    else:
        rare_idx = placement_rng.choice(rare_pool, size=min(rare_n, len(rare_pool)), replace=False)
        dense_candidates = np.setdiff1d(dense_pool, rare_idx, assume_unique=False)
        if len(dense_candidates) < corrupt_n:
            dense_candidates = np.setdiff1d(np.arange(n), rare_idx, assume_unique=False)
        corrupt_idx = placement_rng.choice(dense_candidates, size=min(corrupt_n, len(dense_candidates)), replace=False)

    is_rare = np.zeros(n, dtype=bool)
    is_dense = np.zeros(n, dtype=bool)
    is_corrupt = np.zeros(n, dtype=bool)
    is_rare[rare_idx] = True
    is_dense[dense_pool] = True
    is_corrupt[corrupt_idx] = True

    out["actions_clean"] = actions.copy()
    out["rewards_clean"] = rewards.copy()
    if action_corruption == "flip":
        bad_actions = -actions[is_corrupt]
    elif action_corruption == "local_permute":
        # Pick a behavior action from a nearby dense state, preferring the most
        # different action among local candidates.  This corrupts the supervised
        # actor target while keeping it inside a locally observed action set,
        # unlike a sign flip that often turns a dense sample into an OOD sample.
        try:
            from scipy.spatial import cKDTree
        except ImportError as exc:
            raise RuntimeError("scipy is required for local_permute action corruption") from exc
        obs_std = (observations - observations.mean(axis=0, keepdims=True)) / (
            observations.std(axis=0, keepdims=True) + 1e-6
        )
        donor_pool = dense_pool if len(dense_pool) > 1 else np.arange(n)
        tree = cKDTree(obs_std[donor_pool])
        neighbor_n = min(max(2, local_action_neighbors), len(donor_pool))
        _, local_neighbors = tree.query(obs_std[corrupt_idx], k=neighbor_n, workers=-1)
        if local_neighbors.ndim == 1:
            local_neighbors = local_neighbors[:, None]
        neighbor_idx = donor_pool[local_neighbors]
        action_gap = ((actions[neighbor_idx] - actions[corrupt_idx, None, :]) ** 2).sum(axis=2)
        action_gap[neighbor_idx == corrupt_idx[:, None]] = -np.inf
        donor_idx = neighbor_idx[np.arange(len(corrupt_idx)), np.argmax(action_gap, axis=1)]
        bad_actions = actions[donor_idx]
    else:
        bad_actions = actions[is_corrupt]
    if action_corruption != "none":
        out["actions"][is_corrupt] = (
            (1.0 - action_flip) * actions[is_corrupt]
            + action_flip * bad_actions
            + perturbation_rng.normal(0.0, action_noise, size=bad_actions.shape)
        ).astype(np.float32)
    reward_std = float(rewards.std() + 1e-6)
    if reward_corruption == "quantile_gaussian":
        reward_loc = float(np.quantile(rewards, 0.9) + reward_boost * reward_std)
        out["rewards"][is_corrupt] = perturbation_rng.normal(
            reward_loc,
            reward_noise * reward_std,
            size=is_corrupt.sum(),
        ).astype(np.float32)
    elif reward_corruption == "additive_shift":
        out["rewards"][is_corrupt] = (
            rewards[is_corrupt]
            + reward_boost * reward_std
            + perturbation_rng.normal(0.0, reward_noise * reward_std, size=is_corrupt.sum())
        ).astype(np.float32)
    elif reward_corruption == "symmetric_shift":
        corrupt_n = int(is_corrupt.sum())
        signs = np.ones(corrupt_n, dtype=np.float32)
        signs[: corrupt_n // 2] = -1.0
        perturbation_rng.shuffle(signs)
        out["rewards"][is_corrupt] = (
            rewards[is_corrupt]
            + signs * reward_boost * reward_std
            + perturbation_rng.normal(0.0, reward_noise * reward_std, size=corrupt_n)
        ).astype(np.float32)
    elif reward_corruption == "uniform_replacement":
        out["rewards"][is_corrupt] = perturbation_rng.uniform(
            -30.0 * reward_boost,
            30.0 * reward_boost,
            size=int(is_corrupt.sum()),
        ).astype(np.float32)

    labels = CorruptionLabels(
        is_rare=is_rare,
        is_dense=is_dense,
        is_corrupt=is_corrupt,
        support_score=support.astype(np.float32),
        support_estimator=str(support_estimator),
        support_feature_mode=support_feature_mode,
        support_k=int(support_k),
        rare_support_q=float(rare_support_q),
        dense_support_q=float(dense_support_q),
        corruption_seed=int(seed),
        placement_seed=placement_seed_value,
        perturbation_seed=perturbation_seed_value,
    )
    return out, labels


def labels_to_dict(labels: CorruptionLabels) -> Dict[str, np.ndarray]:
    return {
        "is_rare": labels.is_rare,
        "is_dense": labels.is_dense,
        "is_corrupt": labels.is_corrupt,
        # `design_support_score` is measured before action/reward corruption and
        # defines the benchmark quadrants.  Keep the old key for compatibility
        # with already-generated label files.
        "design_support_score": labels.support_score,
        "support_score": labels.support_score,
        "support_estimator": np.asarray(labels.support_estimator),
        "support_feature_mode": np.asarray(labels.support_feature_mode),
        "support_k": np.asarray(labels.support_k, dtype=np.int64),
        "rare_support_q": np.asarray(labels.rare_support_q, dtype=np.float64),
        "dense_support_q": np.asarray(labels.dense_support_q, dtype=np.float64),
        "corruption_seed": np.asarray(labels.corruption_seed, dtype=np.int64),
        "placement_seed": np.asarray(labels.placement_seed, dtype=np.int64),
        "perturbation_seed": np.asarray(labels.perturbation_seed, dtype=np.int64),
    }
