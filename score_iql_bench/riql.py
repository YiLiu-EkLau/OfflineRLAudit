"""NPZ/Gymnasium-compatible port of the official RIQL core updates.

Source algorithm: Yang et al., ICLR 2024.
This module preserves the five-critic quantile target, Huber Q loss, and
deterministic weighted-BC actor while using this repository's audited dataset,
evaluation, and checkpoint interfaces.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from score_iql_bench.d4rl_iql import D4RLDataset, evaluate_policy, expectile_loss, soft_update


class VectorizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, ensemble_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, out_features))
        self.ensemble_size = ensemble_size
        self.reset_parameters()

    def reset_parameters(self):
        for layer in range(self.ensemble_size):
            nn.init.kaiming_uniform_(self.weight[layer], a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[0])
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return x @ self.weight + self.bias


class VectorizedQ(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, num_critics: int = 5):
        super().__init__()
        self.num_critics = num_critics
        self.net = nn.Sequential(
            VectorizedLinear(state_dim + action_dim, hidden_dim, num_critics),
            nn.ReLU(),
            VectorizedLinear(hidden_dim, hidden_dim, num_critics),
            nn.ReLU(),
            VectorizedLinear(hidden_dim, 1, num_critics),
        )
        for layer in self.net[::2]:
            nn.init.constant_(layer.bias, 0.1)
        nn.init.uniform_(self.net[-1].weight, -3e-3, 3e-3)
        nn.init.uniform_(self.net[-1].bias, -3e-3, 3e-3)

    def forward(self, states, actions):
        state_action = torch.cat([states, actions], dim=-1)
        state_action = state_action.unsqueeze(0).repeat_interleave(self.num_critics, dim=0)
        return self.net(state_action).squeeze(-1)


class ValueFunction(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states):
        return self.net(states).squeeze(-1)


class DeterministicPolicy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, max_action: float = 1.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        self.max_action = max_action

    def forward(self, states):
        return self.max_action * self.net(states)

    def act(self, states, deterministic: bool = True):
        return torch.clamp(self(states), -self.max_action, self.max_action)


def riql_huber_loss(diff, sigma: float = 1.0):
    beta = 1.0 / (sigma**2)
    absolute = torch.abs(diff)
    return torch.where(absolute < beta, 0.5 * absolute.pow(2) / beta, absolute - 0.5 * beta)


def train_riql_d4rl(
    env,
    dataset: D4RLDataset,
    steps: int = 1_000_000,
    batch_size: int = 256,
    discount: float = 0.99,
    tau: float = 0.005,
    expectile: float = 0.7,
    beta: float = 3.0,
    quantile: float = 0.25,
    huber_sigma: float = 1.0,
    num_critics: int = 5,
    max_adv_weight: float = 100.0,
    eval_interval: int = 10_000,
    eval_episodes: int = 10,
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
    observations = torch.tensor(dataset.observations, dtype=torch.float32, device=device)
    actions = torch.tensor(dataset.actions, dtype=torch.float32, device=device)
    rewards = torch.tensor(dataset.rewards, dtype=torch.float32, device=device)
    next_observations = torch.tensor(dataset.next_observations, dtype=torch.float32, device=device)
    terminals = torch.tensor(dataset.terminals, dtype=torch.float32, device=device)
    state_dim = observations.shape[1]
    action_dim = actions.shape[1]

    q = VectorizedQ(state_dim, action_dim, num_critics=num_critics).to(device)
    q_target = copy.deepcopy(q).requires_grad_(False).to(device)
    value = ValueFunction(state_dim).to(device)
    policy = DeterministicPolicy(state_dim, action_dim).to(device)
    opt_q = torch.optim.Adam(q.parameters(), lr=3e-4)
    opt_v = torch.optim.Adam(value.parameters(), lr=3e-4)
    opt_pi = torch.optim.Adam(policy.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pi, T_max=max(1, steps))
    evaluations = []
    losses = []
    start_step = 0

    if resume_from is not None:
        state = torch.load(resume_from, map_location=device, weights_only=False)
        if int(state["total_steps"]) != steps:
            raise ValueError("RIQL checkpoint total_steps differs from requested steps")
        q.load_state_dict(state["q"])
        q_target.load_state_dict(state["q_target"])
        value.load_state_dict(state["value"])
        policy.load_state_dict(state["policy"])
        opt_q.load_state_dict(state["opt_q"])
        opt_v.load_state_dict(state["opt_v"])
        opt_pi.load_state_dict(state["opt_pi"])
        scheduler.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["numpy_rng_state"]
        evaluations = list(state.get("evaluations", []))
        losses = list(state.get("losses", []))
        start_step = int(state["step"])

    n = len(observations)
    for step in range(start_step + 1, steps + 1):
        idx = torch.tensor(rng.integers(0, n, size=batch_size), dtype=torch.long, device=device)
        s = observations[idx]
        a = actions[idx]
        r = rewards[idx]
        ns = next_observations[idx]
        done = terminals[idx]
        with torch.no_grad():
            next_v = value(ns)
            target_q_all = q_target(s, a)
            target_q = torch.quantile(target_q_all, quantile, dim=0)
        v_pred = value(s)
        advantage = target_q - v_pred
        v_loss = expectile_loss(advantage, expectile).mean()
        opt_v.zero_grad(set_to_none=True)
        v_loss.backward()
        opt_v.step()

        q_targets = r + discount * (1.0 - done) * next_v
        q_targets = torch.clamp(q_targets, -100.0, 1000.0).unsqueeze(0)
        q_values = q(s, a)
        q_loss = riql_huber_loss(q_targets - q_values, sigma=huber_sigma).mean()
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        opt_q.step()
        soft_update(q_target, q, tau)

        actor_weights = torch.exp(beta * advantage.detach()).clamp(max=max_adv_weight)
        bc_loss = (policy(s) - a).pow(2).sum(dim=-1)
        pi_loss = (actor_weights * bc_loss).mean()
        opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        opt_pi.step()
        scheduler.step()

        if step == 1 or step == steps or (eval_interval > 0 and step % eval_interval == 0):
            losses.append(
                {
                    "step": step,
                    "q_loss": float(q_loss.detach().cpu()),
                    "v_loss": float(v_loss.detach().cpu()),
                    "pi_loss": float(pi_loss.detach().cpu()),
                    "adv_mean": float(advantage.detach().mean().cpu()),
                    "q_ensemble_std": float(target_q_all.detach().std(dim=0).mean().cpu()),
                }
            )
        if env is not None and eval_interval > 0 and step % eval_interval == 0:
            result = evaluate_policy(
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
            result["step"] = step
            evaluations.append(result)
        if checkpoint_path and checkpoint_interval > 0 and (
            step % checkpoint_interval == 0 or step == steps
        ):
            path = Path(checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "step": step,
                    "total_steps": steps,
                    "q": q.state_dict(),
                    "q_target": q_target.state_dict(),
                    "value": value.state_dict(),
                    "policy": policy.state_dict(),
                    "opt_q": opt_q.state_dict(),
                    "opt_v": opt_v.state_dict(),
                    "opt_pi": opt_pi.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "numpy_rng_state": rng.bit_generator.state,
                    "evaluations": evaluations,
                    "losses": losses,
                },
                path,
            )
    return {
        "evaluations": evaluations,
        "losses": losses,
        "final": evaluations[-1] if evaluations else {},
        "algorithm": {
            "name": "RIQL",
            "port_scope": "official core updates with local NPZ and selectable legacy-D4RL/Gymnasium evaluator",
            "num_critics": num_critics,
            "quantile": quantile,
            "huber_sigma": huber_sigma,
            "deterministic_actor": True,
        },
    }
