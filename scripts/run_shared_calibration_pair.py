"""Paired reward-placement audit with arm-wise, shared, and clean-frozen calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from score_iql_bench.detectors import (
    apply_conditional_rank_calibrator,
    conditional_z_score,
    crossfit_reward_residual,
    detector_report,
    fit_conditional_rank_calibrator,
    matching_balance_report,
    robust_scale,
)
from score_iql_bench.npz_corruption import load_npz_dict


def compact(metrics: dict) -> dict:
    keys = (
        "corruption_auc",
        "rare_clean_fpr",
        "dense_corrupt_recall",
        "matched_support_rare_dense_auc",
        "matched_support_paired_concordance",
        "matched_support_rare_n",
        "matched_support_dense_n",
    )
    result = {key: metrics[key] for key in keys}
    result["critical_error"] = metrics["rare_clean_fpr"] + 1.0 - metrics["dense_corrupt_recall"]
    result["operating_audit"] = metrics["operating_audit"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--dense-data", type=Path, required=True)
    parser.add_argument("--dense-labels", type=Path, required=True)
    parser.add_argument("--random-data", type=Path, required=True)
    parser.add_argument("--random-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--caliper", type=float, default=0.0025)
    args = parser.parse_args()

    clean = load_npz_dict(str(args.clean))
    arms = {
        "dense_support": (load_npz_dict(str(args.dense_data)), load_npz_dict(str(args.dense_labels))),
        "random_global": (load_npz_dict(str(args.random_data)), load_npz_dict(str(args.random_labels))),
    }
    features = np.concatenate([clean["observations"], clean["actions"]], axis=1).astype(np.float32)
    clean_residual = crossfit_reward_residual(
        features, clean["rewards"], folds=args.folds, epochs=args.epochs,
        seed=args.seed, device=args.device,
    )
    arm_residual = {
        name: crossfit_reward_residual(
            features, data["rewards"], folds=args.folds, epochs=args.epochs,
            seed=args.seed, device=args.device,
        )
        for name, (data, _) in arms.items()
    }
    support = np.asarray(arms["dense_support"][1]["design_support_score"], dtype=np.float32)
    clean_calibrator = fit_conditional_rank_calibrator(clean_residual, support, bins=args.bins)
    shared_calibrator = fit_conditional_rank_calibrator(
        np.concatenate([arm_residual["dense_support"], arm_residual["random_global"]]),
        np.concatenate([support, support]),
        bins=args.bins,
    )

    output = {
        "clean": str(args.clean),
        "seed": args.seed,
        "epochs": args.epochs,
        "bins": args.bins,
        "caliper": args.caliper,
        "arms": {},
    }
    for name, (data, labels) in arms.items():
        residual = arm_residual[name]
        scores = {
            "raw_residual": robust_scale(residual),
            "armwise_conditional": conditional_z_score(residual, support, bins=args.bins),
            "shared_conditional": apply_conditional_rank_calibrator(residual, support, shared_calibrator),
            "clean_frozen_conditional": apply_conditional_rank_calibrator(residual, support, clean_calibrator),
        }
        is_rare = labels["is_rare"].astype(bool)
        is_dense = labels["is_dense"].astype(bool)
        is_corrupt = labels["is_corrupt"].astype(bool)
        reports = detector_report(
            {"match_axis": support, **scores},
            is_rare,
            is_corrupt,
            is_dense,
            support_score=support,
            support_match_mode="caliper",
            support_match_caliper=args.caliper,
        )
        rare_clean = is_rare & ~is_corrupt
        dense_corrupt = is_dense & is_corrupt
        balance = matching_balance_report(
            support,
            rare_clean,
            dense_corrupt,
            caliper=args.caliper,
            covariates={
                "clean_residual": clean_residual,
                "arm_residual": residual,
                "state": clean["observations"],
                "clean_reward": clean["rewards"],
            },
        )
        matched_n = min(
            reports["match_axis"]["matched_support_rare_n"],
            reports["match_axis"]["matched_support_dense_n"],
        )
        axis_auc = reports["match_axis"]["matched_support_rare_dense_auc"]
        output["arms"][name] = {
            "protocol_valid": bool(matched_n >= 30 and abs(axis_auc - 0.5) <= 0.15),
            "match_axis_auc": axis_auc,
            "matched_n": matched_n,
            "balance": balance,
            "scores": {score: compact(reports[score]) for score in scores},
        }

    output["delta_dense_minus_random"] = {}
    for score in ("raw_residual", "armwise_conditional", "shared_conditional", "clean_frozen_conditional"):
        dense = output["arms"]["dense_support"]["scores"][score]
        random = output["arms"]["random_global"]["scores"][score]
        output["delta_dense_minus_random"][score] = {
            key: dense[key] - random[key]
            for key in (
                "corruption_auc", "rare_clean_fpr", "dense_corrupt_recall",
                "matched_support_rare_dense_auc", "matched_support_paired_concordance",
                "critical_error",
            )
        }
    failed = {name: {"matched_pairs": arm["matched_n"], "support_auc": arm["match_axis_auc"]}
              for name, arm in output["arms"].items() if not arm["protocol_valid"]}
    if failed:
        raise ValueError(
            "Support matching requires at least 30 pairs and support AUC in [0.35, 0.65] "
            f"in each arm; observed {failed}. Use a larger batch or inspect the support matching."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["delta_dense_minus_random"], indent=2))


if __name__ == "__main__":
    main()
