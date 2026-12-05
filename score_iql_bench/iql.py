from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class IQLResult:
    name: str
    eval_return: float
    eval_common_return: float
    eval_rare_return: float
    behavior_mse: float


def expectile_loss(diff: torch.Tensor, expectile: float = 0.7) -> torch.Tensor:
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return weight * diff.pow(2)


def train_iql_bandit(
    name: str,
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    sample_weights: np.ndarray,
    actor_sample_weights: Optional[np.ndarray],
    support_targets: Optional[np.ndarray],
    eval_states: np.ndarray,
    eval_rare_mask: np.ndarray,
    reward_fn,
    steps: int = 1800,
    support_penalty_coef: float = 0.0,
    support_pretrain_steps: int = 700,
    seed: int = 0,
    device: str = "cuda",
) -> IQLResult:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    s = torch.tensor(states, dtype=torch.float32, device=device)
    a = torch.tensor(actions, dtype=torch.float32, device=device)
    r = torch.tensor(rewards, dtype=torch.float32, device=device)
    w = torch.tensor(sample_weights.astype(np.float32), dtype=torch.float32, device=device)
    w = w / (w.mean() + 1e-6)
    if actor_sample_weights is None:
        w_actor = w
    else:
        w_actor = torch.tensor(actor_sample_weights.astype(np.float32), dtype=torch.float32, device=device)
        w_actor = w_actor / (w_actor.mean() + 1e-6)

    q = MLP(states.shape[1] + actions.shape[1], 1).to(device)
    v = MLP(states.shape[1], 1).to(device)
    pi = MLP(states.shape[1], actions.shape[1]).to(device)
    support_model = None
    if support_targets is not None and support_penalty_coef > 0:
        support_model = MLP(states.shape[1] + actions.shape[1], 1).to(device)
        opt_support = torch.optim.AdamW(support_model.parameters(), lr=3e-4, weight_decay=1e-4)
        support_y = torch.tensor(support_targets.astype(np.float32), dtype=torch.float32, device=device)
        support_y = (support_y - support_y.mean()) / (support_y.std() + 1e-6)
        n_train = len(states)
        batch_support = min(512, n_train)
        for _ in range(support_pretrain_steps):
            idx = torch.tensor(rng.integers(0, n_train, size=batch_support), dtype=torch.long, device=device)
            pred = support_model(torch.cat([s[idx], a[idx]], dim=1)).squeeze(-1)
            loss = nn.functional.mse_loss(pred, support_y[idx])
            opt_support.zero_grad(set_to_none=True)
            loss.backward()
            opt_support.step()
        for param in support_model.parameters():
            param.requires_grad_(False)
        support_model.eval()
    opt_q = torch.optim.AdamW(q.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(v.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(pi.parameters(), lr=3e-4, weight_decay=1e-4)

    batch = min(512, len(states))
    beta = 3.0
    for _ in range(steps):
        idx = torch.tensor(rng.integers(0, len(states), size=batch), dtype=torch.long, device=device)
        sb, ab, rb, wb, wab = s[idx], a[idx], r[idx], w[idx], w_actor[idx]

        q_pred = q(torch.cat([sb, ab], dim=1)).squeeze(-1)
        q_loss = (wb * nn.functional.huber_loss(q_pred, rb, reduction="none", delta=1.0)).mean()
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        opt_q.step()

        with torch.no_grad():
            q_det = q(torch.cat([sb, ab], dim=1)).squeeze(-1)
        v_pred = v(sb).squeeze(-1)
        v_loss = (wb * expectile_loss(q_det - v_pred)).mean()
        opt_v.zero_grad(set_to_none=True)
        v_loss.backward()
        opt_v.step()

        with torch.no_grad():
            adv = q(torch.cat([sb, ab], dim=1)).squeeze(-1) - v(sb).squeeze(-1)
            aw = torch.clamp(torch.exp(beta * adv), max=100.0) * wab
        pi_pred = pi(sb)
        pi_loss = (aw[:, None] * (pi_pred - ab).pow(2)).mean()
        if support_model is not None:
            support_pred = support_model(torch.cat([sb, pi_pred], dim=1)).squeeze(-1)
            pi_loss = pi_loss + support_penalty_coef * support_pred.mean()
        opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        opt_pi.step()

    with torch.no_grad():
        es = torch.tensor(eval_states, dtype=torch.float32, device=device)
        pred_actions = pi(es).cpu().numpy()
    rewards_eval = reward_fn(eval_states, pred_actions)
    ret = float(rewards_eval.mean())
    common_mask = ~eval_rare_mask
    common_ret = float(rewards_eval[common_mask].mean()) if common_mask.any() else float("nan")
    rare_ret = float(rewards_eval[eval_rare_mask].mean()) if eval_rare_mask.any() else float("nan")
    mse = float(np.mean((pred_actions - actions.mean(axis=0, keepdims=True)) ** 2))
    return IQLResult(name=name, eval_return=ret, eval_common_return=common_ret, eval_rare_return=rare_ret, behavior_mse=mse)
