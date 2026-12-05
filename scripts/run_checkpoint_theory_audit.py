"""Post-hoc theory audit using a frozen IQL representation.

The script fits ridge linear Bellman
heads on sufficient statistics after controlled rare-clean and dense-corrupt
deletions, then evaluates against clean held-out Bellman targets.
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

from score_iql_bench.d4rl_iql import MLP, load_npz_dataset
from score_iql_bench.npz_corruption import load_npz_dict


ALPHAS = (0.0, 0.25, 0.5, 0.75)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SHIFT_SCALES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
RIDGE_MULTIPLIERS = (1e-4, 1e-3, 1e-2)


def hidden_features(model: MLP, x: torch.Tensor) -> torch.Tensor:
    # MLP is Linear-ReLU-Linear-ReLU-Linear.  Freeze the representation before
    # the scalar Q head so every intervention is compared in the same feature space.
    return model.net[:4](x)


def add_stats(
    gram: torch.Tensor,
    clean_rhs: torch.Tensor,
    corrupt_rhs: torch.Tensor,
    slot: tuple[int, ...],
    phi: torch.Tensor,
    clean_target: torch.Tensor,
    corrupt_shift: torch.Tensor,
) -> None:
    if phi.shape[0] == 0:
        return
    gram[slot] += phi.T @ phi
    clean_rhs[slot] += phi.T @ clean_target
    corrupt_rhs[slot] += phi.T @ corrupt_shift


def evaluation_mse(theta: np.ndarray, stats: dict[str, np.ndarray]) -> float:
    n = stats["n"]
    if n <= 0:
        return float("nan")
    value = (
        theta @ stats["gram"] @ theta
        - 2.0 * theta @ stats["rhs"]
        + stats["target_sq"]
    ) / n
    return float(max(value, 0.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=270719)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--eval-fraction", type=float, default=0.2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--allow-incomplete-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    raw = load_npz_dict(str(args.dataset))
    labels = load_npz_dict(str(args.labels))
    dataset = load_npz_dataset(
        str(args.dataset),
        normalize_obs=True,
        normalize_locomotion_rewards=True,
    )
    n_full = len(dataset.observations)
    if len(labels["is_rare"]) != n_full:
        raise ValueError("dataset and labels have different lengths")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    checkpoint_step = int(checkpoint["step"])
    checkpoint_total = int(checkpoint.get("total_steps", checkpoint_step))
    if checkpoint_step != checkpoint_total and not args.allow_incomplete_checkpoint:
        raise RuntimeError(
            f"checkpoint is incomplete: {checkpoint_step}/{checkpoint_total}; "
            "pass --allow-incomplete-checkpoint only for a smoke test"
        )

    state_dim = dataset.observations.shape[1]
    action_dim = dataset.actions.shape[1]
    q = MLP(state_dim + action_dim, 1).to(device)
    v = MLP(state_dim, 1).to(device)
    q.load_state_dict(checkpoint["q1_target"])
    v.load_state_dict(checkpoint["v"])
    q.eval()
    v.eval()
    feature_dim = int(q.net[-1].in_features)

    rng = np.random.default_rng(args.seed)
    selected = np.arange(n_full)
    if args.max_samples is not None and args.max_samples < n_full:
        selected = np.sort(rng.choice(n_full, size=args.max_samples, replace=False))
    n = len(selected)
    eval_mask = rng.random(n) < args.eval_fraction
    # Guarantee nonempty train and evaluation partitions in small smoke tests.
    if not eval_mask.any() or eval_mask.all():
        eval_mask[: max(1, int(args.eval_fraction * n))] = True
        eval_mask[-1] = False
    train_mask = ~eval_mask

    is_rare = labels["is_rare"].astype(bool)[selected]
    is_dense = labels["is_dense"].astype(bool)[selected]
    is_corrupt = labels["is_corrupt"].astype(bool)[selected]
    rare_clean = is_rare & ~is_corrupt
    dense_corrupt = is_dense & is_corrupt
    if not (rare_clean & train_mask).any() or not (dense_corrupt & train_mask).any():
        raise RuntimeError("selected training split lacks a critical quadrant")

    clean_rewards = raw.get("rewards_clean")
    if clean_rewards is None:
        raise ValueError("dataset must contain rewards_clean for the counterfactual audit")
    clean_rewards = clean_rewards.astype(np.float32)[selected] * dataset.reward_scale
    corrupt_rewards = dataset.rewards[selected]
    reward_shift = corrupt_rewards - clean_rewards
    observations = dataset.observations[selected]
    actions = dataset.actions[selected]
    next_observations = dataset.next_observations[selected]
    terminals = dataset.terminals[selected]

    # Per replicate: group 0 is the always-retained stratum, groups 1:5 are
    # rare-clean quartiles, and groups 5:9 are dense-corrupt quartiles.
    group_ids = np.zeros((args.replicates, n), dtype=np.int64)
    for rep in range(args.replicates):
        rep_rng = np.random.default_rng(args.seed + 1009 * rep)
        rare_u = rep_rng.random(n)
        corrupt_u = rep_rng.random(n)
        rare_bins = np.minimum((4 * rare_u).astype(np.int64), 3)
        corrupt_bins = np.minimum((4 * corrupt_u).astype(np.int64), 3)
        group_ids[rep, rare_clean] = 1 + rare_bins[rare_clean]
        group_ids[rep, dense_corrupt] = 5 + corrupt_bins[dense_corrupt]

    grams = torch.zeros(
        (args.replicates, 9, feature_dim, feature_dim),
        dtype=torch.float32,
        device=device,
    )
    clean_rhs = torch.zeros(
        (args.replicates, 9, feature_dim), dtype=torch.float32, device=device
    )
    corrupt_rhs = torch.zeros_like(clean_rhs)
    eval_names = ("all", "rare_clean", "dense_corrupt")
    eval_grams = {
        name: torch.zeros((feature_dim, feature_dim), device=device)
        for name in eval_names
    }
    eval_rhs = {
        name: torch.zeros(feature_dim, device=device) for name in eval_names
    }
    eval_target_sq = {name: 0.0 for name in eval_names}
    eval_counts = {name: 0 for name in eval_names}

    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            end = min(n, start + args.batch_size)
            obs = torch.as_tensor(observations[start:end], device=device)
            act = torch.as_tensor(actions[start:end], device=device)
            next_obs = torch.as_tensor(next_observations[start:end], device=device)
            done = torch.as_tensor(terminals[start:end], device=device)
            clean_reward = torch.as_tensor(clean_rewards[start:end], device=device)
            shift = torch.as_tensor(reward_shift[start:end], device=device)
            phi = hidden_features(q, torch.cat([obs, act], dim=-1))
            clean_target = clean_reward + args.discount * (1.0 - done) * v(
                next_obs
            ).squeeze(-1)

            local_train = train_mask[start:end]
            for rep in range(args.replicates):
                local_groups = group_ids[rep, start:end]
                for group in range(9):
                    mask_np = local_train & (local_groups == group)
                    if not mask_np.any():
                        continue
                    mask = torch.as_tensor(mask_np, device=device)
                    add_stats(
                        grams,
                        clean_rhs,
                        corrupt_rhs,
                        (rep, group),
                        phi[mask],
                        clean_target[mask],
                        shift[mask],
                    )

            masks = {
                "all": eval_mask[start:end],
                "rare_clean": eval_mask[start:end] & rare_clean[start:end],
                "dense_corrupt": eval_mask[start:end] & dense_corrupt[start:end],
            }
            for name, mask_np in masks.items():
                if not mask_np.any():
                    continue
                mask = torch.as_tensor(mask_np, device=device)
                p = phi[mask]
                y = clean_target[mask]
                eval_grams[name] += p.T @ p
                eval_rhs[name] += p.T @ y
                eval_target_sq[name] += float((y * y).sum().cpu())
                eval_counts[name] += int(mask_np.sum())

    grams_np = grams.cpu().numpy().astype(np.float64)
    clean_rhs_np = clean_rhs.cpu().numpy().astype(np.float64)
    corrupt_rhs_np = corrupt_rhs.cpu().numpy().astype(np.float64)
    eval_stats = {
        name: {
            "gram": eval_grams[name].cpu().numpy().astype(np.float64),
            "rhs": eval_rhs[name].cpu().numpy().astype(np.float64),
            "target_sq": float(eval_target_sq[name]),
            "n": int(eval_counts[name]),
        }
        for name in eval_names
    }

    rows = []
    eye = np.eye(feature_dim, dtype=np.float64)
    for rep in range(args.replicates):
        full_gram = grams_np[rep].sum(axis=0)
        ridge_scale = float(np.trace(full_gram) / feature_dim)
        for ridge_multiplier in RIDGE_MULTIPLIERS:
            ridge = ridge_multiplier * ridge_scale
            for alpha in ALPHAS:
                rare_first = 1 + int(round(4 * alpha))
                rare_slots = list(range(rare_first, 5))
                for beta in BETAS:
                    corrupt_first = 5 + int(round(4 * beta))
                    corrupt_slots = list(range(corrupt_first, 9)) if beta < 1 else []
                    slots = [0, *rare_slots, *corrupt_slots]
                    gram = grams_np[rep, slots].sum(axis=0)
                    rhs_clean = clean_rhs_np[rep, slots].sum(axis=0)
                    rhs_shift = corrupt_rhs_np[rep, corrupt_slots].sum(axis=0) if corrupt_slots else np.zeros(feature_dim)
                    regularized = gram + ridge * eye
                    try:
                        inverse = np.linalg.inv(regularized)
                    except np.linalg.LinAlgError:
                        inverse = np.linalg.pinv(regularized, hermitian=True)
                    inv_rare_gram = inverse @ eval_stats["rare_clean"]["gram"]
                    rare_leverage = float(
                        np.trace(inv_rare_gram) / eval_stats["rare_clean"]["n"]
                    )
                    clean_theta = inverse @ rhs_clean
                    for shift_scale in SHIFT_SCALES:
                        displacement = inverse @ (shift_scale * rhs_shift)
                        theta = clean_theta + displacement
                        rows.append(
                            {
                                "replicate": rep,
                                "ridge_multiplier": ridge_multiplier,
                                "rare_clean_fpr": alpha,
                                "dense_corrupt_recall": beta,
                                "shift_scale": shift_scale,
                                "rare_leverage": rare_leverage,
                                "parameter_displacement_norm": float(
                                    np.linalg.norm(displacement)
                                ),
                                "clean_probe_mse_all": evaluation_mse(
                                    theta, eval_stats["all"]
                                ),
                                "clean_probe_mse_rare_clean": evaluation_mse(
                                    theta, eval_stats["rare_clean"]
                                ),
                                "clean_probe_mse_dense_corrupt": evaluation_mse(
                                    theta, eval_stats["dense_corrupt"]
                                ),
                            }
                        )

    monotone_checks = []
    for rep in range(args.replicates):
        for ridge_multiplier in RIDGE_MULTIPLIERS:
            values = []
            for alpha in ALPHAS:
                row = next(
                    item
                    for item in rows
                    if item["replicate"] == rep
                    and item["ridge_multiplier"] == ridge_multiplier
                    and item["rare_clean_fpr"] == alpha
                    and item["dense_corrupt_recall"] == 0.0
                    and item["shift_scale"] == 0.0
                )
                values.append(row["rare_leverage"])
            monotone_checks.append(bool(np.all(np.diff(values) >= -1e-12)))

    best_recall = {}
    for shift_scale in SHIFT_SCALES:
        cells = [
            row
            for row in rows
            if row["ridge_multiplier"] == 1e-3
            and row["rare_clean_fpr"] == 0.0
            and row["shift_scale"] == shift_scale
        ]
        means = {
            str(beta): float(
                np.mean(
                    [
                        row["clean_probe_mse_all"]
                        for row in cells
                        if row["dense_corrupt_recall"] == beta
                    ]
                )
            )
            for beta in BETAS
        }
        best_recall[str(shift_scale)] = {
            "mean_mse_by_recall": means,
            "best_recall": float(min(means, key=means.get)),
        }

    crossover_rows = []
    for rep in range(args.replicates):
        for ridge_multiplier in RIDGE_MULTIPLIERS:
            cells = [
                row
                for row in rows
                if row["replicate"] == rep
                and row["ridge_multiplier"] == ridge_multiplier
                and row["rare_clean_fpr"] == 0.0
                and row["dense_corrupt_recall"] == 0.0
            ]
            mse = {
                row["shift_scale"]: row["clean_probe_mse_all"] for row in cells
            }
            coefficients = np.polyfit(
                np.asarray([0.0, 1.0, 2.0]),
                np.asarray([mse[0.0], mse[1.0], mse[2.0]]),
                deg=2,
            )
            oracle_mse = next(
                row["clean_probe_mse_all"]
                for row in rows
                if row["replicate"] == rep
                and row["ridge_multiplier"] == ridge_multiplier
                and row["rare_clean_fpr"] == 0.0
                and row["dense_corrupt_recall"] == 1.0
                and row["shift_scale"] == 0.0
            )
            roots = np.roots(
                [coefficients[0], coefficients[1], coefficients[2] - oracle_mse]
            )
            positive_roots = sorted(
                float(root.real)
                for root in roots
                if abs(root.imag) < 1e-7 and root.real > 0
            )
            crossover_rows.append(
                {
                    "replicate": rep,
                    "ridge_multiplier": ridge_multiplier,
                    "quadratic_coefficients": coefficients.tolist(),
                    "oracle_mse": float(oracle_mse),
                    "positive_crossover_scale": (
                        positive_roots[0] if positive_roots else None
                    ),
                    "oracle_better_at_observed_scale_1": bool(
                        oracle_mse < mse[1.0]
                    ),
                }
            )

    payload = {
        "audit_type": "frozen_iql_posthoc_bellman_probe",
        "dataset": str(args.dataset),
        "labels": str(args.labels),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "checkpoint_total_steps": checkpoint_total,
        "dataset_size_full": n_full,
        "dataset_size_audited": n,
        "train_size": int(train_mask.sum()),
        "eval_size": int(eval_mask.sum()),
        "feature_dim": feature_dim,
        "reward_scale": float(dataset.reward_scale),
        "seed": args.seed,
        "replicates": args.replicates,
        "critical_train_counts": {
            "rare_clean": int((rare_clean & train_mask).sum()),
            "dense_corrupt": int((dense_corrupt & train_mask).sum()),
        },
        "critical_eval_counts": {
            "rare_clean": int((rare_clean & eval_mask).sum()),
            "dense_corrupt": int((dense_corrupt & eval_mask).sum()),
        },
        "rare_leverage_monotone_fraction": float(np.mean(monotone_checks)),
        "best_recall_by_shift_scale_at_ridge_1e-3": best_recall,
        "oracle_crossover_quadratic_at_alpha_0": crossover_rows,
        "rows": rows,
        "probe_setup": {
            "representation_fit": "full dataset before probe split",
            "readout": "ridge linear Bellman regression",
            "target_intervention": "reward-target shift scaling",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "audit_type",
                    "checkpoint_step",
                    "dataset_size_audited",
                    "critical_train_counts",
                    "critical_eval_counts",
                    "rare_leverage_monotone_fraction",
                    "best_recall_by_shift_scale_at_ridge_1e-3",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
