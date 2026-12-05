from dataclasses import dataclass

import numpy as np


@dataclass
class OfflineBanditData:
    states: np.ndarray
    actions: np.ndarray
    rewards_obs: np.ndarray
    rewards_true: np.ndarray
    is_rare: np.ndarray
    is_corrupt: np.ndarray
    is_dense: np.ndarray


def expert_action(states: np.ndarray) -> np.ndarray:
    a0 = np.sin(states[:, 0]) + 0.35 * states[:, 1]
    a1 = np.cos(states[:, 1]) - 0.25 * states[:, 0]
    return np.stack([a0, a1], axis=1).astype(np.float32)


def true_reward(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    target = expert_action(states)
    action_loss = np.sum((actions - target) ** 2, axis=1)
    rare_bonus = 0.6 * (states[:, 0] + states[:, 1] > 3.8)
    return (1.0 + rare_bonus - action_loss).astype(np.float32)


def make_offline_bandit(
    n: int = 6000,
    rare_frac: float = 0.05,
    dense_corrupt_frac: float = 0.12,
    rare_reward_noise: float = 0.35,
    corrupt_reward_loc: float = 1.8,
    corrupt_reward_scale: float = 0.25,
    corrupt_action_flip: float = 1.0,
    seed: int = 0,
) -> OfflineBanditData:
    rng = np.random.default_rng(seed)
    is_rare = rng.random(n) < rare_frac

    states = np.empty((n, 2), dtype=np.float32)
    states[~is_rare] = rng.normal(loc=(0.0, 0.0), scale=(0.85, 0.85), size=((~is_rare).sum(), 2))
    rare_t = rng.uniform(1.4, 3.6, size=is_rare.sum())
    states[is_rare, 0] = rare_t + rng.normal(0.0, 0.08, size=is_rare.sum())
    states[is_rare, 1] = 0.45 + 0.58 * rare_t + rng.normal(0.0, 0.10, size=is_rare.sum())

    base_actions = expert_action(states)
    behavior_noise = np.where(is_rare[:, None], 0.16, 0.18)
    actions = (base_actions + rng.normal(0.0, behavior_noise, size=base_actions.shape)).astype(np.float32)

    rewards_true = true_reward(states, actions)
    rewards_obs = rewards_true.copy()
    rewards_obs[is_rare] += rng.normal(0.0, rare_reward_noise, size=is_rare.sum()).astype(np.float32)

    radius = np.linalg.norm(states, axis=1)
    dense_candidates = np.flatnonzero((~is_rare) & (radius < np.quantile(radius[~is_rare], 0.45)))
    corrupt_count = max(1, int(dense_corrupt_frac * n))
    corrupt_idx = rng.choice(dense_candidates, size=min(corrupt_count, len(dense_candidates)), replace=False)
    is_corrupt = np.zeros(n, dtype=bool)
    is_corrupt[corrupt_idx] = True

    if corrupt_action_flip > 0:
        bad_actions = -expert_action(states[is_corrupt])
        actions[is_corrupt] = (
            (1.0 - corrupt_action_flip) * actions[is_corrupt]
            + corrupt_action_flip * bad_actions
            + rng.normal(0.0, 0.08, size=bad_actions.shape)
        ).astype(np.float32)

    rewards_true = true_reward(states, actions)
    rewards_obs[~is_rare] = rewards_true[~is_rare]
    rewards_obs[is_corrupt] = rng.normal(
        loc=corrupt_reward_loc,
        scale=corrupt_reward_scale,
        size=is_corrupt.sum(),
    ).astype(np.float32)
    rewards_obs += rng.normal(0.0, 0.03, size=n).astype(np.float32)

    is_dense = np.zeros(n, dtype=bool)
    is_dense[dense_candidates] = True
    return OfflineBanditData(
        states=states,
        actions=actions,
        rewards_obs=rewards_obs.astype(np.float32),
        rewards_true=rewards_true.astype(np.float32),
        is_rare=is_rare,
        is_corrupt=is_corrupt,
        is_dense=is_dense,
    )


def make_eval_states(n: int = 4096, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rare = rng.random(n) < 0.12
    states = np.empty((n, 2), dtype=np.float32)
    states[~rare] = rng.normal(loc=(0.0, 0.0), scale=(0.9, 0.9), size=((~rare).sum(), 2))
    rare_t = rng.uniform(1.4, 3.6, size=rare.sum())
    states[rare, 0] = rare_t + rng.normal(0.0, 0.09, size=rare.sum())
    states[rare, 1] = 0.45 + 0.58 * rare_t + rng.normal(0.0, 0.11, size=rare.sum())
    return states
