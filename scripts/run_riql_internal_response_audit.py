"""Post-hoc RIQL suppression and response-concentration audit.

Suppression scores compare RIQL's clipped Huber critic gradient with the
unbounded quadratic-gradient baseline. Other scores describe where the trained
objective concentrates gradient or loss; they are not called interventions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.d4rl_iql import load_npz_dataset
from score_iql_bench.detectors import detector_report, matching_balance_report, robust_scale
from score_iql_bench.npz_corruption import load_npz_dict
from score_iql_bench.riql import (
    DeterministicPolicy,
    ValueFunction,
    VectorizedQ,
    riql_huber_loss,
)


def compact(report: dict) -> dict:
    keys = (
        "corruption_auc",
        "rare_clean_fpr",
        "dense_corrupt_recall",
        "dense_recall_at_rare_fpr_25",
        "rare_fpr_at_dense_recall_50",
        "matched_support_rare_dense_auc",
        "matched_support_paired_concordance",
        "matched_support_dense_recall_at_rare_fpr_25",
        "matched_support_rare_fpr_at_dense_recall_50",
        "matched_support_rare_n",
        "matched_support_dense_n",
    )
    return {
        name: {key: values[key] for key in keys if key in values}
        for name, values in report.items()
    }


def trajectory_fraction(data: dict) -> np.ndarray:
    n = len(data["observations"])
    boundary = np.asarray(data.get("terminals", np.zeros(n)), dtype=bool)
    boundary |= np.asarray(data.get("timeouts", np.zeros(n)), dtype=bool)
    out = np.zeros(n, dtype=np.float32)
    start = 0
    for end in np.flatnonzero(boundary):
        out[start:end + 1] = np.linspace(0.0, 1.0, end - start + 1, dtype=np.float32)
        start = end + 1
    if start < n:
        out[start:] = np.linspace(0.0, 1.0, n - start, dtype=np.float32)
    return out


def strict_grid(scores: dict, support: np.ndarray, corrupt: np.ndarray) -> dict:
    result = {}
    iqr = float(np.quantile(support, 0.75) - np.quantile(support, 0.25))
    radius = max(1e-6, 0.05 * iqr)
    for rare_q in (0.70, 0.75, 0.80):
        rare_threshold = float(np.quantile(support, rare_q))
        rare = support >= rare_threshold
        for dense_q in (0.20, 0.25, 0.30):
            dense_threshold = float(np.quantile(support, dense_q))
            dense = support <= dense_threshold
            if np.any(rare & dense):
                raise AssertionError("strict support strata overlap")
            report = detector_report(
                scores,
                rare,
                corrupt,
                dense,
                include_operating_audit=False,
            )
            result[f"rare_q{rare_q:.2f}_dense_q{dense_q:.2f}"] = {
                "rare_q": rare_q,
                "dense_q": dense_q,
                "threshold_gap": rare_threshold - dense_threshold,
                "band_radius": radius,
                "rare_threshold_band_mass": float(
                    (np.abs(support - rare_threshold) <= radius).mean()
                ),
                "dense_threshold_band_mass": float(
                    (np.abs(support - dense_threshold) <= radius).mean()
                ),
                "strict_rare_clean_n": int((rare & ~corrupt).sum()),
                "strict_dense_corrupt_n": int((dense & corrupt).sum()),
                "report": compact(report),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--scores-out", type=Path, default=None,
        help="Optional NPZ containing per-sample scores and frozen cohort masks.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--huber-sigma", type=float, default=1.0)
    parser.add_argument("--actor-beta", type=float, default=3.0)
    parser.add_argument("--actor-max-weight", type=float, default=100.0)
    parser.add_argument("--quantile", type=float, default=0.25)
    parser.add_argument("--support-match-caliper", type=float, default=0.02)
    parser.add_argument("--max-n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=270720)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    dataset = load_npz_dataset(
        str(args.dataset),
        normalize_obs=True,
        normalize_locomotion_rewards=True,
        normalize_obs_with_next=True,
    )
    raw_dataset = load_npz_dict(str(args.dataset))
    labels = load_npz_dict(str(args.labels))
    support = labels.get("design_support_score", labels.get("support_score"))
    if support is None or len(support) != len(dataset.observations):
        raise ValueError("labels lack an aligned frozen design support score")
    support = support.astype(np.float32)
    is_rare = labels["is_rare"].astype(bool)
    is_dense = labels["is_dense"].astype(bool)
    is_corrupt = labels["is_corrupt"].astype(bool)

    selected = np.arange(len(support))
    if args.max_n > 0 and args.max_n < len(selected):
        selected = np.sort(
            np.random.default_rng(args.seed).choice(selected, args.max_n, replace=False)
        )
    support = support[selected]
    is_rare, is_dense, is_corrupt = (
        is_rare[selected], is_dense[selected], is_corrupt[selected]
    )
    clean_actions = raw_dataset.get("actions_clean", raw_dataset["actions"])[selected]
    clean_rewards = raw_dataset.get("rewards_clean", raw_dataset["rewards"])[selected]
    trajectory_pos = trajectory_fraction(raw_dataset)[selected]

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    step = int(checkpoint["step"])
    total_steps = int(checkpoint.get("total_steps", step))
    if step != total_steps:
        raise RuntimeError(f"RIQL checkpoint is incomplete: {step}/{total_steps}")
    q_state = checkpoint["q"]
    first_weight = q_state["net.0.weight"]
    num_critics = int(first_weight.shape[0])
    hidden_dim = int(first_weight.shape[2])
    state_dim = dataset.observations.shape[1]
    action_dim = dataset.actions.shape[1]
    q = VectorizedQ(state_dim, action_dim, hidden_dim, num_critics).to(device)
    q_target = VectorizedQ(state_dim, action_dim, hidden_dim, num_critics).to(device)
    value = ValueFunction(state_dim, hidden_dim).to(device)
    policy = DeterministicPolicy(state_dim, action_dim, hidden_dim).to(device)
    q.load_state_dict(q_state)
    q_target.load_state_dict(checkpoint["q_target"])
    value.load_state_dict(checkpoint["value"])
    policy.load_state_dict(checkpoint["policy"])
    q.eval(); q_target.eval(); value.eval(); policy.eval()

    names = (
        "riql_abs_td",
        "riql_huber_loss",
        "riql_huber_gradient_magnitude",
        "riql_final_layer_gradient_magnitude",
        "riql_huber_clipping_activation",
        "riql_huber_relative_attenuation",
        "riql_huber_gradient_reduction",
        "riql_final_layer_gradient_attenuation",
        "riql_q_ensemble_std",
        "riql_actor_bc",
        "riql_actor_weighted_bc",
    )
    raw_scores = {name: np.empty(len(selected), dtype=np.float32) for name in names}
    beta_huber = 1.0 / (args.huber_sigma**2)
    with torch.no_grad():
        for start in range(0, len(selected), args.batch_size):
            end = min(len(selected), start + args.batch_size)
            index = selected[start:end]
            states = torch.as_tensor(dataset.observations[index], device=device)
            actions = torch.as_tensor(dataset.actions[index], device=device)
            rewards = torch.as_tensor(dataset.rewards[index], device=device)
            next_states = torch.as_tensor(dataset.next_observations[index], device=device)
            terminals = torch.as_tensor(dataset.terminals[index], device=device)
            target = rewards + args.discount * (1.0 - terminals) * value(next_states)
            q_values = q(states, actions)
            difference = target.unsqueeze(0) - q_values
            absolute = difference.abs()
            quadratic_gradient = absolute / beta_huber
            huber_gradient = torch.clamp(quadratic_gradient, max=1.0)
            clipping_activation = (absolute >= beta_huber).to(absolute.dtype)
            relative_attenuation = torch.where(
                quadratic_gradient > 0,
                1.0 - huber_gradient / quadratic_gradient,
                torch.zeros_like(quadratic_gradient),
            )
            gradient_reduction = quadratic_gradient - huber_gradient
            state_action = torch.cat([states, actions], dim=-1)
            expanded = state_action.unsqueeze(0).repeat_interleave(num_critics, dim=0)
            hidden = q.net[:-1](expanded)
            representation_norm = torch.sqrt(hidden.pow(2).sum(dim=-1) + 1.0)
            final_gradient = huber_gradient * representation_norm
            final_gradient_attenuation = gradient_reduction * representation_norm
            target_q_all = q_target(states, actions)
            advantage = torch.quantile(target_q_all, args.quantile, dim=0) - value(states)
            actor_weight = torch.exp(args.actor_beta * advantage).clamp(
                max=args.actor_max_weight
            )
            actor_bc = (policy(states) - actions).pow(2).sum(dim=-1)
            batch_scores = {
                "riql_abs_td": absolute.mean(dim=0),
                "riql_huber_loss": riql_huber_loss(
                    difference, sigma=args.huber_sigma
                ).mean(dim=0),
                "riql_huber_gradient_magnitude": huber_gradient.mean(dim=0),
                "riql_final_layer_gradient_magnitude": final_gradient.mean(dim=0),
                "riql_huber_clipping_activation": clipping_activation.mean(dim=0),
                "riql_huber_relative_attenuation": relative_attenuation.mean(dim=0),
                "riql_huber_gradient_reduction": gradient_reduction.mean(dim=0),
                "riql_final_layer_gradient_attenuation": final_gradient_attenuation.mean(dim=0),
                "riql_q_ensemble_std": target_q_all.std(dim=0),
                "riql_actor_bc": actor_bc,
                "riql_actor_weighted_bc": actor_weight * actor_bc,
            }
            for name, values in batch_scores.items():
                raw_scores[name][start:end] = values.cpu().numpy()

    scores = {name: robust_scale(values) for name, values in raw_scores.items()}
    report = detector_report(
        scores,
        is_rare,
        is_corrupt,
        is_dense,
        support_score=support,
        support_match_mode="caliper",
        support_match_caliper=args.support_match_caliper,
    )
    rare_clean = is_rare & ~is_corrupt
    dense_corrupt = is_dense & is_corrupt
    matching_balance = matching_balance_report(
        support,
        rare_clean,
        dense_corrupt,
        caliper=args.support_match_caliper,
        covariates={
            "state": dataset.observations[selected],
            "clean_action": clean_actions,
            "clean_reward": clean_rewards,
            "trajectory_fraction": trajectory_pos,
            "absolute_td": raw_scores["riql_abs_td"],
        },
    )
    score_means = {
        name: {
            "all": float(values.mean()),
            "clean": float(values[~is_corrupt].mean()),
            "corrupt": float(values[is_corrupt].mean()),
            "REC": float(values[rare_clean].mean()),
            "DEC": float(values[dense_corrupt].mean()),
        }
        for name, values in scores.items()
    }
    strict_score_names = (
        "riql_abs_td",
        "riql_huber_clipping_activation",
        "riql_huber_relative_attenuation",
        "riql_huber_gradient_reduction",
        "riql_final_layer_gradient_attenuation",
    )
    strict_scores = {name: scores[name] for name in strict_score_names}
    output = {
        "dataset": str(args.dataset),
        "labels": str(args.labels),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": step,
        "n": len(selected),
        "num_critics": num_critics,
        "support_estimator": str(
            np.asarray(labels.get("support_estimator", np.asarray("legacy_projected_knn"))).item()
        ),
        "naming": {
            "REC": "rarity-enriched clean cohort",
            "DEC": "density-enriched corrupt cohort",
            "MCC": "support-caliper matched critical cohorts",
        },
        "scope": "RIQL post-hoc suppression and response concentration",
        "score_semantics": {
            "suppression": [
                "riql_huber_clipping_activation",
                "riql_huber_relative_attenuation",
                "riql_huber_gradient_reduction",
                "riql_final_layer_gradient_attenuation",
            ],
            "response_concentration": [
                "riql_abs_td",
                "riql_huber_loss",
                "riql_huber_gradient_magnitude",
                "riql_final_layer_gradient_magnitude",
                "riql_q_ensemble_std",
                "riql_actor_bc",
                "riql_actor_weighted_bc",
            ],
            "attenuation_baseline": "unbounded quadratic critic gradient abs(TD)/HuberBeta",
            "huber_beta": beta_huber,
        },
        "report": report,
        "compact": compact(report),
        "score_means": score_means,
        "matching_balance": matching_balance,
        "strict_strata_sensitivity": strict_grid(strict_scores, support, is_corrupt),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    if args.scores_out is not None:
        args.scores_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.scores_out,
            support=support,
            is_rare=is_rare,
            is_dense=is_dense,
            is_corrupt=is_corrupt,
            **raw_scores,
        )
    print(json.dumps(output["compact"], indent=2))


if __name__ == "__main__":
    main()
