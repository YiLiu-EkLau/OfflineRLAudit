from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn


class RewardModel(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class GaussianBehaviorModel(nn.Module):
    """Diagonal-Gaussian action model used only as an operational support view."""

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.mean = nn.Linear(128, action_dim)
        self.log_std = nn.Linear(128, action_dim)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(states)
        return self.mean(hidden), self.log_std(hidden).clamp(-5.0, 2.0)


def crossfit_behavior_action_nll(
    states: np.ndarray,
    actions: np.ndarray,
    folds: int = 3,
    epochs: int = 10,
    seed: int = 0,
    device: str = "cuda",
) -> np.ndarray:
    """Cross-fitted `-log pi_b(a|s)` rarity score fitted before corruption.

    A diagonal Gaussian behavior model estimates the support coordinate.
    Each fold is scored by a model trained on the other folds.
    """

    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions):
        raise ValueError("states and actions must be aligned two-dimensional arrays")
    if len(states) < folds or folds < 2 or epochs < 1:
        raise ValueError("require folds>=2, epochs>=1, and at least one sample per fold")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(states))
    fold_ids = np.empty(len(states), dtype=np.int64)
    for fold, part in enumerate(np.array_split(permutation, folds)):
        fold_ids[part] = fold

    nll = np.empty(len(states), dtype=np.float32)
    log_two_pi = float(np.log(2.0 * np.pi))
    for fold in range(folds):
        train = fold_ids != fold
        held = ~train
        state_mean = states[train].mean(axis=0, keepdims=True)
        state_std = states[train].std(axis=0, keepdims=True) + 1e-6
        action_mean = actions[train].mean(axis=0, keepdims=True)
        action_std = actions[train].std(axis=0, keepdims=True) + 1e-6
        state_train = (states[train] - state_mean) / state_std
        action_train = (actions[train] - action_mean) / action_std
        state_held = (states[held] - state_mean) / state_std
        action_held = (actions[held] - action_mean) / action_std

        torch.manual_seed(seed + fold)
        model = GaussianBehaviorModel(states.shape[1], actions.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        x_train = torch.as_tensor(state_train, device=device)
        y_train = torch.as_tensor(action_train, device=device)
        batch_size = min(512, len(x_train))
        for _ in range(epochs):
            order = torch.randperm(len(x_train), device=device)
            for start in range(0, len(x_train), batch_size):
                batch = order[start : start + batch_size]
                mean, log_std = model(x_train[batch])
                inverse_variance = torch.exp(-2.0 * log_std)
                loss = 0.5 * (
                    (y_train[batch] - mean).pow(2) * inverse_variance
                    + 2.0 * log_std
                    + log_two_pi
                ).sum(dim=-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            x_held = torch.as_tensor(state_held, device=device)
            y_held = torch.as_tensor(action_held, device=device)
            mean, log_std = model(x_held)
            held_nll = 0.5 * (
                (y_held - mean).pow(2) * torch.exp(-2.0 * log_std)
                + 2.0 * log_std
                + log_two_pi
            ).sum(dim=-1)
        nll[held] = held_nll.cpu().numpy().astype(np.float32)

    return robust_scale(nll)


def crossfit_reward_residual(
    features: np.ndarray,
    rewards: np.ndarray,
    folds: int = 3,
    epochs: int = 90,
    seed: int = 0,
    device: str = "cuda",
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(features))
    fold_ids = np.empty(len(features), dtype=np.int64)
    for fold, part in enumerate(np.array_split(idx, folds)):
        fold_ids[part] = fold

    residual = np.empty(len(features), dtype=np.float32)
    x_np = features.astype(np.float32)
    y_np = rewards.astype(np.float32)
    x_mean, x_std = x_np.mean(axis=0, keepdims=True), x_np.std(axis=0, keepdims=True) + 1e-6
    x_np = (x_np - x_mean) / x_std

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    for fold in range(folds):
        train = fold_ids != fold
        held = ~train
        torch.manual_seed(seed + fold)
        model = RewardModel(x_np.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        x_train = torch.tensor(x_np[train], device=device)
        y_train = torch.tensor(y_np[train], device=device)
        n_train = x_train.shape[0]
        batch = min(512, n_train)
        for _ in range(epochs):
            perm = torch.randperm(n_train, device=device)
            for start in range(0, n_train, batch):
                b = perm[start : start + batch]
                loss = nn.functional.huber_loss(model(x_train[b]), y_train[b], delta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = model(torch.tensor(x_np[held], device=device)).cpu().numpy()
        residual[held] = np.abs(pred - y_np[held])
    return residual


def conditional_z_score(residual: np.ndarray, support: np.ndarray, bins: int = 10) -> np.ndarray:
    quantiles = np.quantile(support, np.linspace(0, 1, bins + 1))
    out = np.empty_like(residual, dtype=np.float32)
    for b in range(bins):
        lo, hi = quantiles[b], quantiles[b + 1]
        mask = (support >= lo) & (support <= hi if b == bins - 1 else support < hi)
        vals = residual[mask]
        if len(vals) < 8:
            out[mask] = robust_scale(residual)[mask]
            continue
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(len(vals), dtype=np.float32)
        ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float32)
        out[mask] = ranks / (len(vals) + 1.0)
    return out.astype(np.float32)


def pca_context_score(features: np.ndarray) -> np.ndarray:
    x = features.astype(np.float32)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    score = x @ vt[0]
    return robust_scale(score)


def state_progress_context(states: np.ndarray) -> np.ndarray:
    x = states.astype(np.float32)
    return robust_scale(x.mean(axis=1))


def conditional_context_rank_score(
    residual: np.ndarray,
    support: np.ndarray,
    context: np.ndarray,
    support_bins: int = 10,
    context_bins: int = 4,
    min_bin: int = 24,
) -> np.ndarray:
    support_edges = np.quantile(support, np.linspace(0, 1, support_bins + 1))
    context_edges = np.quantile(context, np.linspace(0, 1, context_bins + 1))
    fallback = conditional_z_score(residual, support, bins=support_bins)
    out = fallback.copy()

    for sb in range(support_bins):
        s_lo, s_hi = support_edges[sb], support_edges[sb + 1]
        s_mask = (support >= s_lo) & (support <= s_hi if sb == support_bins - 1 else support < s_hi)
        for cb in range(context_bins):
            c_lo, c_hi = context_edges[cb], context_edges[cb + 1]
            c_mask = (context >= c_lo) & (context <= c_hi if cb == context_bins - 1 else context < c_hi)
            mask = s_mask & c_mask
            vals = residual[mask]
            if len(vals) < min_bin:
                continue
            order = np.argsort(vals, kind="mergesort")
            ranks = np.empty(len(vals), dtype=np.float32)
            ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float32)
            out[mask] = ranks / (len(vals) + 1.0)
    return out.astype(np.float32)


# Keep the experiment imports compatible; external users can use .api.
from ._metrics import (
    knn_support_score,
    robust_scale,
    fit_conditional_rank_calibrator,
    apply_conditional_rank_calibrator,
    _binary_auc,
    _recall_at_fpr,
    _fpr_at_recall,
    _hist_overlap,
    _overlap_range,
    _caliper_matched_pairs,
    _caliper_matched_masks,
    _paired_concordance,
    randomized_top_budget,
    randomized_fixed_fir,
    randomized_fixed_recall,
    operating_audit,
    _standardized_mean_difference,
    _ks_distance,
    matching_balance_report,
    detector_report,
)
