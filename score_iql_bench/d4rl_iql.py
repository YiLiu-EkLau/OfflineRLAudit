from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianPolicy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.backbone = MLP(state_dim, action_dim, hidden_dim=hidden_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.backbone(states)
        log_std = torch.clamp(self.log_std, -5.0, 2.0)
        return mean, log_std.expand_as(mean)

    def log_prob(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        mean, log_std = self(states)
        dist = Normal(mean, log_std.exp())
        return dist.log_prob(actions).sum(dim=-1)

    def act(self, states: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        mean, log_std = self(states)
        if deterministic:
            return mean
        return Normal(mean, log_std.exp()).sample()


@dataclass
class D4RLDataset:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminals: np.ndarray
    obs_mean: np.ndarray
    obs_std: np.ndarray
    reward_scale: float


def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return weight * diff.pow(2)


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def load_d4rl_dataset(env, normalize_obs: bool = True) -> D4RLDataset:
    raw = env.get_dataset()
    return dataset_from_dict(raw, normalize_obs=normalize_obs)


def locomotion_reward_scale(
    rewards: np.ndarray,
    terminals: np.ndarray,
    timeouts: np.ndarray,
) -> float:
    episode_returns = []
    running_return = 0.0
    for reward, terminal, timeout in zip(rewards, terminals, timeouts):
        running_return += float(reward)
        if terminal > 0.5 or timeout > 0.5:
            episode_returns.append(running_return)
            running_return = 0.0
    if running_return != 0.0 or not episode_returns:
        episode_returns.append(running_return)
    return_range = float(np.max(episode_returns) - np.min(episode_returns))
    return 1000.0 / return_range if return_range > 1e-8 else 1.0


def dataset_from_dict(
    raw: Dict[str, np.ndarray],
    normalize_obs: bool = True,
    normalize_locomotion_rewards: bool = False,
    normalize_obs_with_next: bool = False,
) -> D4RLDataset:
    observations = raw["observations"].astype(np.float32)
    actions = raw["actions"].astype(np.float32)
    rewards = raw["rewards"].astype(np.float32)
    terminals = raw.get("terminals", raw.get("dones"))
    if terminals is None:
        raise ValueError("dataset must contain either 'terminals' or 'dones'")
    terminals = terminals.astype(np.float32)
    timeouts = raw.get("timeouts", np.zeros_like(terminals)).astype(np.float32)
    reward_scale = 1.0
    if normalize_locomotion_rewards:
        reference_rewards = raw.get("rewards_clean", rewards).astype(np.float32)
        reward_scale = locomotion_reward_scale(reference_rewards, terminals, timeouts)
        rewards = rewards * reward_scale
    if "next_observations" in raw:
        next_observations = raw["next_observations"].astype(np.float32)
        keep = np.ones(len(observations), dtype=bool)
    else:
        next_observations = observations[1:].copy()
        keep = np.ones(len(observations) - 1, dtype=bool)
        keep &= timeouts[:-1] < 0.5
        observations = observations[:-1]
        actions = actions[:-1]
        rewards = rewards[:-1]
        terminals = terminals[:-1]
    observations = observations[keep]
    actions = actions[keep]
    rewards = rewards[keep]
    next_observations = next_observations[keep]
    terminals = terminals[keep]

    normalization_data = (
        np.concatenate([observations, next_observations], axis=0)
        if normalize_obs_with_next
        else observations
    )
    obs_mean = normalization_data.mean(axis=0, keepdims=True).astype(np.float32)
    obs_std = (normalization_data.std(axis=0, keepdims=True) + 1e-3).astype(np.float32)
    if normalize_obs:
        observations = (observations - obs_mean) / obs_std
        next_observations = (next_observations - obs_mean) / obs_std
    else:
        obs_mean = np.zeros_like(obs_mean)
        obs_std = np.ones_like(obs_std)

    return D4RLDataset(
        observations=observations.astype(np.float32),
        actions=actions.astype(np.float32),
        rewards=rewards.astype(np.float32),
        next_observations=next_observations.astype(np.float32),
        terminals=terminals.astype(np.float32),
        obs_mean=obs_mean,
        obs_std=obs_std,
        reward_scale=reward_scale,
    )


def load_npz_dataset(
    path: str,
    normalize_obs: bool = True,
    normalize_locomotion_rewards: bool = False,
    normalize_obs_with_next: bool = False,
) -> D4RLDataset:
    with np.load(path) as raw:
        data = {key: raw[key] for key in raw.files}
    return dataset_from_dict(
        data,
        normalize_obs=normalize_obs,
        normalize_locomotion_rewards=normalize_locomotion_rewards,
        normalize_obs_with_next=normalize_obs_with_next,
    )


def evaluate_policy(
    env,
    policy: GaussianPolicy,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    episodes: int,
    device: str,
    seed: Optional[int] = None,
    ref_min_score: Optional[float] = None,
    ref_max_score: Optional[float] = None,
) -> Dict[str, float]:
    if (ref_min_score is None) != (ref_max_score is None):
        raise ValueError("ref_min_score and ref_max_score must be provided together")
    returns = []
    max_steps = getattr(env, "_max_episode_steps", 1000)
    policy.eval()
    for episode in range(episodes):
        if seed is None:
            reset_out = env.reset()
        else:
            try:
                reset_out = env.reset(seed=seed + episode)
            except TypeError:  # Legacy Gym/D4RL reset has no seed keyword.
                if hasattr(env, "seed"):
                    env.seed(seed + episode)
                reset_out = env.reset()
        obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        done = False
        total = 0.0
        steps = 0
        while not done and steps < max_steps:
            obs_norm = ((obs[None].astype(np.float32) - obs_mean) / obs_std).astype(np.float32)
            with torch.no_grad():
                action = policy.act(torch.tensor(obs_norm, dtype=torch.float32, device=device)).cpu().numpy()[0]
            if hasattr(env, "action_space"):
                action = np.clip(action, env.action_space.low, env.action_space.high)
            step_out = env.step(action)
            if len(step_out) == 5:
                obs, reward, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                obs, reward, done, _ = step_out
            total += float(reward)
            steps += 1
        returns.append(total)
    policy.train()
    mean_return = float(np.mean(returns))
    if ref_min_score is not None and ref_max_score is not None:
        denom = float(ref_max_score) - float(ref_min_score)
        if denom <= 0.0:
            raise ValueError("ref_max_score must be larger than ref_min_score")
        score = 100.0 * (mean_return - float(ref_min_score)) / denom
    elif hasattr(env, "get_normalized_score"):
        score = float(env.get_normalized_score(mean_return) * 100.0)
    else:
        score = float("nan")
    return {"return": mean_return, "normalized_score": score}


def train_iql_d4rl(
    env,
    dataset: D4RLDataset,
    sample_weights: Optional[np.ndarray] = None,
    actor_sample_weights: Optional[np.ndarray] = None,
    reference_actions: Optional[np.ndarray] = None,
    eval_masks: Optional[Dict[str, np.ndarray]] = None,
    steps: int = 1_000_000,
    batch_size: int = 256,
    discount: float = 0.99,
    tau: float = 0.005,
    expectile: float = 0.7,
    beta: float = 3.0,
    max_adv_weight: float = 100.0,
    eval_interval: int = 5000,
    eval_episodes: int = 5,
    seed: int = 0,
    device: str = "cuda",
    ref_min_score: Optional[float] = None,
    ref_max_score: Optional[float] = None,
    checkpoint_path: Optional[str] = None,
    checkpoint_interval: int = 0,
    resume_from: Optional[str] = None,
) -> Dict[str, object]:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    obs = torch.tensor(dataset.observations, dtype=torch.float32, device=device)
    actions = torch.tensor(dataset.actions, dtype=torch.float32, device=device)
    rewards = torch.tensor(dataset.rewards, dtype=torch.float32, device=device)
    next_obs = torch.tensor(dataset.next_observations, dtype=torch.float32, device=device)
    terminals = torch.tensor(dataset.terminals, dtype=torch.float32, device=device)
    if sample_weights is None:
        sample_weights = np.ones(len(dataset.observations), dtype=np.float32)
    if actor_sample_weights is None:
        actor_sample_weights = sample_weights
    sample_weights = sample_weights.astype(np.float32)
    actor_sample_weights = actor_sample_weights.astype(np.float32)
    sample_weights = sample_weights / (sample_weights.mean() + 1e-6)
    actor_sample_weights = actor_sample_weights / (actor_sample_weights.mean() + 1e-6)
    weights = torch.tensor(sample_weights, dtype=torch.float32, device=device)
    actor_weights = torch.tensor(actor_sample_weights, dtype=torch.float32, device=device)

    state_dim = obs.shape[1]
    action_dim = actions.shape[1]
    q1 = MLP(state_dim + action_dim, 1).to(device)
    q2 = MLP(state_dim + action_dim, 1).to(device)
    q1_target = MLP(state_dim + action_dim, 1).to(device)
    q2_target = MLP(state_dim + action_dim, 1).to(device)
    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())
    v = MLP(state_dim, 1).to(device)
    policy = GaussianPolicy(state_dim, action_dim).to(device)

    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    opt_v = torch.optim.Adam(v.parameters(), lr=3e-4)
    opt_pi = torch.optim.Adam(policy.parameters(), lr=3e-4)
    actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pi, T_max=max(1, steps))

    n = len(dataset.observations)
    evaluations = []
    losses = []
    start_step = 0
    if resume_from is not None:
        state = torch.load(resume_from, map_location=device, weights_only=False)
        for model, key in (
            (q1, "q1"),
            (q2, "q2"),
            (q1_target, "q1_target"),
            (q2_target, "q2_target"),
            (v, "v"),
            (policy, "policy"),
        ):
            model.load_state_dict(state[key])
        opt_q.load_state_dict(state["opt_q"])
        opt_v.load_state_dict(state["opt_v"])
        opt_pi.load_state_dict(state["opt_pi"])
        actor_scheduler.load_state_dict(state["actor_scheduler"])
        rng.bit_generator.state = state["numpy_rng_state"]
        start_step = int(state["step"])
        checkpoint_total_steps = int(state.get("total_steps", steps))
        if checkpoint_total_steps != steps:
            raise ValueError(
                f"checkpoint was configured for {checkpoint_total_steps} total steps, "
                f"but this run requests {steps}"
            )
        evaluations = list(state.get("evaluations", []))
        losses = list(state.get("losses", []))
        if start_step > steps:
            raise ValueError(f"checkpoint step {start_step} exceeds requested steps {steps}")

    for step in range(start_step + 1, steps + 1):
        idx = torch.tensor(rng.integers(0, n, size=batch_size), dtype=torch.long, device=device)
        s, a, r, ns, done = obs[idx], actions[idx], rewards[idx], next_obs[idx], terminals[idx]
        w, aw_data = weights[idx], actor_weights[idx]
        sa = torch.cat([s, a], dim=-1)

        # Match CORL/official IQL: cache next-V and the target-Q advantage,
        # update V, update/soft-update Q, then update the actor with the cached
        # (pre-V-update) advantage.
        with torch.no_grad():
            min_q = torch.minimum(q1_target(sa), q2_target(sa)).squeeze(-1)
            next_v = v(ns).squeeze(-1)
        v_pred = v(s).squeeze(-1)
        adv = min_q - v_pred
        v_loss = (w * expectile_loss(adv, expectile)).mean()
        opt_v.zero_grad(set_to_none=True)
        v_loss.backward()
        opt_v.step()

        with torch.no_grad():
            target_q = r + discount * (1.0 - done) * next_v
        q1_pred = q1(sa).squeeze(-1)
        q2_pred = q2(sa).squeeze(-1)
        q_loss = 0.5 * ((
            w * (q1_pred - target_q).pow(2)
        ).mean() + (
            w * (q2_pred - target_q).pow(2)
        ).mean())
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        opt_q.step()

        soft_update(q1_target, q1, tau)
        soft_update(q2_target, q2, tau)

        with torch.no_grad():
            adv_weights = torch.clamp(torch.exp(beta * adv), max=max_adv_weight) * aw_data
        pi_loss = -(adv_weights * policy.log_prob(s, a)).mean()
        opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        opt_pi.step()
        actor_scheduler.step()

        if step == 1 or step == steps or (eval_interval > 0 and step % eval_interval == 0):
            losses.append(
                {
                    "step": step,
                    "q_loss": float(q_loss.detach().cpu()),
                    "v_loss": float(v_loss.detach().cpu()),
                    "pi_loss": float(pi_loss.detach().cpu()),
                    "adv_mean": float(adv.detach().mean().cpu()),
                    "adv_std": float(adv.detach().std().cpu()),
                }
            )

        if env is not None and eval_interval > 0 and step % eval_interval == 0:
            eval_result = evaluate_policy(
                env,
                policy,
                dataset.obs_mean,
                dataset.obs_std,
                eval_episodes,
                device,
                seed=seed + 10_000,
                ref_min_score=ref_min_score,
                ref_max_score=ref_max_score,
            )
            eval_result["step"] = step
            evaluations.append(eval_result)

        if (
            checkpoint_path is not None
            and checkpoint_interval > 0
            and (step % checkpoint_interval == 0 or step == steps)
        ):
            path = Path(checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "step": step,
                    "total_steps": steps,
                    "q1": q1.state_dict(),
                    "q2": q2.state_dict(),
                    "q1_target": q1_target.state_dict(),
                    "q2_target": q2_target.state_dict(),
                    "v": v.state_dict(),
                    "policy": policy.state_dict(),
                    "opt_q": opt_q.state_dict(),
                    "opt_v": opt_v.state_dict(),
                    "opt_pi": opt_pi.state_dict(),
                    "actor_scheduler": actor_scheduler.state_dict(),
                    "numpy_rng_state": rng.bit_generator.state,
                    "evaluations": evaluations,
                    "losses": losses,
                },
                path,
            )

    proxy = {}
    if reference_actions is not None:
        policy.eval()
        with torch.no_grad():
            pred = policy.act(obs).detach().cpu().numpy()
        ref = reference_actions.astype(np.float32)
        sq = ((pred - ref) ** 2).sum(axis=1)
        proxy["action_mse"] = float(sq.mean())
        if eval_masks:
            for mask_name, mask in eval_masks.items():
                mask = np.asarray(mask, dtype=bool)
                if mask.any():
                    proxy[f"action_mse_{mask_name}"] = float(sq[mask].mean())
        policy.train()

    return {
        "evaluations": evaluations,
        "losses": losses,
        "proxy": proxy,
        "final": evaluations[-1] if evaluations else {},
    }
