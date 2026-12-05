import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.detectors import (
    conditional_context_rank_score,
    conditional_z_score,
    crossfit_behavior_action_nll,
    crossfit_reward_residual,
    detector_report,
    knn_support_score,
    matching_balance_report,
    pca_context_score,
    robust_scale,
    state_progress_context,
)
from score_iql_bench.npz_corruption import load_npz_dict


def trajectory_fraction(data: dict) -> np.ndarray:
    """Position in [0,1] within each recorded trajectory."""
    n = len(data["observations"])
    terminal = np.asarray(data.get("terminals", np.zeros(n)), dtype=bool)
    timeout = np.asarray(data.get("timeouts", np.zeros(n)), dtype=bool)
    boundary = terminal | timeout
    out = np.zeros(n, dtype=np.float32)
    start = 0
    for end in np.flatnonzero(boundary):
        length = end - start + 1
        out[start:end + 1] = np.linspace(0.0, 1.0, length, dtype=np.float32)
        start = end + 1
    if start < n:
        out[start:] = np.linspace(0.0, 1.0, n - start, dtype=np.float32)
    return out


def summarize_report(report):
    compact = {}
    for name, metrics in report.items():
        compact[name] = {
            key: metrics[key]
            for key in [
                "corruption_auc",
                "rare_clean_fpr",
                "dense_corrupt_recall",
                "rare_common_fpr_gap",
                "dense_recall_at_rare_fpr_25",
                "rare_fpr_at_dense_recall_50",
                "matched_support_rare_dense_auc",
                "matched_support_paired_concordance",
                "matched_support_pair_mean_abs_gap",
                "matched_support_pair_max_abs_gap",
                "matched_support_dense_recall_at_rare_fpr_25",
                "matched_support_rare_fpr_at_dense_recall_50",
                "matched_support_rare_n",
                "matched_support_dense_n",
            ]
            if key in metrics
        }
    return compact


def strict_strata_sensitivity(scores, design_support, is_corrupt):
    """Separated-threshold audit; unlike MCC, these strata are disjoint."""
    output = {}
    iqr = float(np.quantile(design_support, 0.75) - np.quantile(design_support, 0.25))
    band_radius = max(1e-6, 0.05 * iqr)
    for rare_q in (0.70, 0.75, 0.80):
        rare_threshold = float(np.quantile(design_support, rare_q))
        strict_rare = design_support >= rare_threshold
        for dense_q in (0.20, 0.25, 0.30):
            dense_threshold = float(np.quantile(design_support, dense_q))
            if dense_threshold >= rare_threshold:
                raise AssertionError("strict support thresholds are not separated")
            strict_dense = design_support <= dense_threshold
            if np.any(strict_rare & strict_dense):
                raise AssertionError("strict rare and dense strata overlap")
            report = detector_report(
                scores,
                strict_rare,
                is_corrupt,
                strict_dense,
                support_score=None,
                include_operating_audit=False,
            )
            key = f"rare_q{rare_q:.2f}_dense_q{dense_q:.2f}"
            output[key] = {
                "rare_q": rare_q,
                "dense_q": dense_q,
                "rare_threshold": rare_threshold,
                "dense_threshold": dense_threshold,
                "threshold_gap": rare_threshold - dense_threshold,
                "band_radius": band_radius,
                "rare_threshold_band_mass": float(
                    (np.abs(design_support - rare_threshold) <= band_radius).mean()
                ),
                "dense_threshold_band_mass": float(
                    (np.abs(design_support - dense_threshold) <= band_radius).mean()
                ),
                "strict_rare_clean_n": int((strict_rare & ~is_corrupt).sum()),
                "strict_dense_corrupt_n": int((strict_dense & is_corrupt).sum()),
                "report": summarize_report(report),
            }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--detector-epochs", type=int, default=30)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument(
        "--observed-support-estimator",
        choices=["knn", "design"],
        default="knn",
        help="Use recomputed kNN support or the frozen design score for conditioning.",
    )
    parser.add_argument(
        "--observed-support-features",
        choices=["auto", "state_action", "state", "action"],
        default="auto",
    )
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--context", choices=["progress", "pca"], default="pca")
    parser.add_argument("--context-bins", type=int, default=4)
    parser.add_argument("--min-context-bin", type=int, default=24)
    parser.add_argument("--hybrid-alpha", type=float, default=0.5)
    parser.add_argument(
        "--match-support-source",
        choices=["design", "observed"],
        default="design",
        help="Support axis used to form matched-support slices. 'design' uses the pre-corruption score saved with labels.",
    )
    parser.add_argument("--support-match-caliper", type=float, default=0.02)
    parser.add_argument("--min-matched-n", type=int, default=30)
    parser.add_argument("--max-match-axis-auc-deviation", type=float, default=0.15)
    parser.add_argument("--min-dense-stays-dense", type=float, default=0.60)
    parser.add_argument("--strict-protocol", action="store_true")
    parser.add_argument("--max-n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--include-action-response", action="store_true",
        help="Audit cross-fitted behavior-action NLL and its support-conditioned version.",
    )
    args = parser.parse_args()

    data = load_npz_dict(str(args.dataset))
    labels = load_npz_dict(str(args.labels))
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    rewards = data["rewards"].astype(np.float32)
    clean_actions = data.get("actions_clean", actions).astype(np.float32)
    clean_rewards = data.get("rewards_clean", rewards).astype(np.float32)
    trajectory_pos = trajectory_fraction(data)
    is_rare = labels["is_rare"].astype(bool)
    is_dense = labels["is_dense"].astype(bool)
    is_corrupt = labels["is_corrupt"].astype(bool)
    design_support = labels.get("design_support_score", labels.get("support_score"))
    if design_support is None:
        raise ValueError("labels must contain design_support_score or legacy support_score")
    design_support = design_support.astype(np.float32)

    if args.max_n > 0 and len(observations) > args.max_n:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(np.arange(len(observations)), size=args.max_n, replace=False))
        observations, actions, rewards = observations[idx], actions[idx], rewards[idx]
        clean_actions, clean_rewards, trajectory_pos = (
            clean_actions[idx], clean_rewards[idx], trajectory_pos[idx]
        )
        is_rare, is_dense, is_corrupt = is_rare[idx], is_dense[idx], is_corrupt[idx]
        design_support = design_support[idx]

    features = np.concatenate([observations, actions], axis=1)
    if args.observed_support_estimator == "design":
        support_mode = "frozen_design"
        support = design_support.copy()
    else:
        support_mode = args.observed_support_features
        if support_mode == "auto":
            saved_mode = labels.get("support_feature_mode", np.asarray("state_action"))
            support_mode = str(np.asarray(saved_mode).item())
            if support_mode == "precomputed":
                support_mode = "state_action"
        support_features = {
            "state_action": features,
            "state": observations,
            "action": actions,
        }[support_mode]
        support = knn_support_score(
            support_features, k=min(args.knn_k, max(1, len(support_features) - 2))
        )
    residual = crossfit_reward_residual(
        features,
        rewards,
        folds=args.folds,
        epochs=args.detector_epochs,
        seed=args.seed,
        device=args.device,
    )
    raw = robust_scale(residual)
    cond = conditional_z_score(residual, support, bins=args.bins)
    context = pca_context_score(observations) if args.context == "pca" else state_progress_context(observations)
    context_cond = conditional_context_rank_score(
        residual,
        support,
        context,
        support_bins=args.bins,
        context_bins=args.context_bins,
        min_bin=args.min_context_bin,
    )
    hybrid = (args.hybrid_alpha * raw + (1.0 - args.hybrid_alpha) * context_cond).astype(np.float32)
    evaluated_scores = {
        "support": support,
        "raw_residual": raw,
        "conditional_residual": cond,
        "context_conditional": context_cond,
        "hybrid_context": hybrid,
    }
    action_response = None
    if args.include_action_response:
        action_response = crossfit_behavior_action_nll(
            observations,
            actions,
            folds=args.folds,
            epochs=args.detector_epochs,
            seed=args.seed,
            device=args.device,
        )
        evaluated_scores["action_nll_response"] = action_response
        evaluated_scores["conditional_action_nll_response"] = conditional_z_score(
            action_response, support, bins=args.bins
        )
    match_support = design_support if args.match_support_source == "design" else support
    report = detector_report(
        {
            "match_axis_sanity": match_support,
            **evaluated_scores,
        },
        is_rare,
        is_corrupt,
        is_dense,
        support_score=match_support,
        support_match_mode="caliper",
        support_match_caliper=args.support_match_caliper,
    )
    support_corr = float(np.corrcoef(design_support, support)[0, 1]) if len(support) > 1 else float("nan")
    rare_clean = is_rare & (~is_corrupt)
    dense_corrupt = is_dense & is_corrupt
    balance_covariates = {
        "state": observations,
        "clean_action": clean_actions,
        "clean_reward": clean_rewards,
        "trajectory_fraction": trajectory_pos,
        "reward_prediction_difficulty": residual,
        **({"action_prediction_difficulty": action_response} if action_response is not None else {}),
    }
    matching_balance = matching_balance_report(
        match_support,
        rare_clean,
        dense_corrupt,
        caliper=args.support_match_caliper,
        covariates=balance_covariates,
    )
    caliper_sensitivity = {}
    for caliper in sorted({0.0025, 0.005, 0.01, 0.02, args.support_match_caliper}):
        caliper_report = detector_report(
            evaluated_scores,
            is_rare,
            is_corrupt,
            is_dense,
            support_score=match_support,
            support_match_mode="caliper",
            support_match_caliper=caliper,
            include_operating_audit=False,
        )
        caliper_sensitivity[f"{caliper:g}"] = {
            "matching_balance": matching_balance_report(
                match_support,
                rare_clean,
                dense_corrupt,
                caliper=caliper,
                covariates=balance_covariates,
            ),
            "mcc": {
                name: {
                    "auc": values.get("matched_support_rare_dense_auc", float("nan")),
                    "paired_concordance": values.get(
                        "matched_support_paired_concordance", float("nan")
                    ),
                }
                for name, values in caliper_report.items()
            },
        }
    support_metrics = report["support"]
    match_axis_auc = report["match_axis_sanity"].get("matched_support_rare_dense_auc", float("nan"))
    matched_rare_n = int(support_metrics.get("matched_support_rare_n", 0))
    matched_dense_n = int(support_metrics.get("matched_support_dense_n", 0))
    dense_stays_dense = (
        float((support[dense_corrupt] <= np.median(support)).mean()) if dense_corrupt.any() else float("nan")
    )
    protocol_checks = {
        "matched_count_ok": min(matched_rare_n, matched_dense_n) >= args.min_matched_n,
        "match_axis_balance_ok": bool(
            np.isfinite(match_axis_auc) and abs(match_axis_auc - 0.5) <= args.max_match_axis_auc_deviation
        ),
        "dense_quadrant_preserved": bool(
            np.isfinite(dense_stays_dense) and dense_stays_dense >= args.min_dense_stays_dense
        ),
    }
    protocol_audit = {
        "matched_support_min_n": min(matched_rare_n, matched_dense_n),
        "matched_support_at_least_min_each": protocol_checks["matched_count_ok"],
        "match_axis_matched_auc": match_axis_auc,
        "design_support_mean_rare_clean": float(design_support[rare_clean].mean()) if rare_clean.any() else float("nan"),
        "design_support_mean_dense_corrupt": float(design_support[dense_corrupt].mean())
        if dense_corrupt.any()
        else float("nan"),
        "observed_support_mean_rare_clean": float(support[rare_clean].mean()) if rare_clean.any() else float("nan"),
        "observed_support_mean_dense_corrupt": float(support[dense_corrupt].mean())
        if dense_corrupt.any()
        else float("nan"),
        "dense_corrupt_observed_low_rarity_fraction": dense_stays_dense,
        "thresholds": {
            "min_matched_n": args.min_matched_n,
            "max_match_axis_auc_deviation": args.max_match_axis_auc_deviation,
            "min_dense_stays_dense": args.min_dense_stays_dense,
        },
        "checks": protocol_checks,
        "protocol_valid": all(protocol_checks.values()),
    }
    payload = {
        "dataset": str(args.dataset),
        "labels": str(args.labels),
        "n": int(len(observations)),
        "rare_n": int(is_rare.sum()),
        "dense_n": int(is_dense.sum()),
        "corrupt_n": int(is_corrupt.sum()),
        "match_support_source": args.match_support_source,
        "observed_support_feature_mode": support_mode,
        "observed_support_estimator": args.observed_support_estimator,
        "design_support_estimator": str(
            np.asarray(labels.get("support_estimator", np.asarray("legacy_unknown"))).item()
        ),
        "support_match_mode": "caliper",
        "support_match_caliper": args.support_match_caliper,
        "design_observed_support_corr": support_corr,
        "design_observed_support_mae": float(np.mean(np.abs(design_support - support))),
        "design_observed_support_mae_corrupt": float(np.mean(np.abs(design_support[is_corrupt] - support[is_corrupt])))
        if is_corrupt.any()
        else float("nan"),
        "protocol_audit": protocol_audit,
        "matching_balance": matching_balance,
        "caliper_sensitivity": caliper_sensitivity,
        "report": report,
        "compact": summarize_report(report),
        "strict_strata_sensitivity": strict_strata_sensitivity(
            evaluated_scores, design_support, is_corrupt
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["compact"], indent=2))
    print(json.dumps({"protocol_audit": protocol_audit}, indent=2))
    if args.strict_protocol and not protocol_audit["protocol_valid"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
