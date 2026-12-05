#!/usr/bin/env python
"""Choose an in-support local-action corruption before launching full audits."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_iql_bench.detectors import knn_support_score
from score_iql_bench.npz_corruption import load_npz_dict, make_support_corruption


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--reference-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=(0.05, 0.10, 0.20, 0.30, 0.50))
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    clean = load_npz_dict(str(args.clean))
    ref = load_npz_dict(str(args.reference_labels))
    design_support = np.asarray(ref["design_support_score"], dtype=np.float32)
    rows = []
    for alpha in args.alphas:
        corrupted, labels = make_support_corruption(
            clean,
            rare_frac=0.08,
            dense_corrupt_frac=0.12,
            rare_support_q=0.55,
            dense_support_q=0.75,
            action_flip=alpha,
            action_corruption="local_permute",
            local_action_neighbors=32,
            action_noise=args.noise,
            reward_corruption="none",
            corruption_selection="dense_support",
            seed=args.seed,
            placement_seed=args.seed,
            perturbation_seed=9001,
            precomputed_support=design_support,
            support_estimator=str(np.asarray(ref.get("support_estimator", "precomputed")).item()),
        )
        observed = knn_support_score(
            np.concatenate([corrupted["observations"], corrupted["actions"]], axis=1),
            k=20,
        )
        dense_corrupt = labels.is_dense & labels.is_corrupt
        action_delta = np.linalg.norm(
            corrupted["actions"][labels.is_corrupt]
            - corrupted["actions_clean"][labels.is_corrupt],
            axis=1,
        )
        rows.append({
            "alpha": alpha,
            "noise": args.noise,
            "dense_corrupt_observed_low_rarity_fraction": float(
                (observed[dense_corrupt] <= np.median(observed)).mean()
            ),
            "design_support_mean_dense_corrupt": float(design_support[dense_corrupt].mean()),
            "observed_support_mean_dense_corrupt": float(observed[dense_corrupt].mean()),
            "action_delta_mean": float(action_delta.mean()),
            "action_delta_q50": float(np.quantile(action_delta, 0.5)),
            "action_delta_q90": float(np.quantile(action_delta, 0.9)),
        })

    payload = {"clean": str(args.clean), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
