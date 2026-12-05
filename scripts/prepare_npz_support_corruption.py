import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.npz_corruption import labels_to_dict, load_npz_dict, make_support_corruption, save_npz_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels-out", type=Path, required=True)
    parser.add_argument("--rare-frac", type=float, default=0.05)
    parser.add_argument("--dense-corrupt-frac", type=float, default=0.12)
    parser.add_argument("--rare-support-q", type=float, default=0.75)
    parser.add_argument("--dense-support-q", type=float, default=0.55)
    parser.add_argument("--action-flip", type=float, default=1.0)
    parser.add_argument("--action-corruption", choices=["flip", "local_permute", "none"], default="local_permute")
    parser.add_argument("--local-action-neighbors", type=int, default=32)
    parser.add_argument("--action-noise", type=float, default=0.03)
    parser.add_argument("--reward-boost", type=float, default=2.0)
    parser.add_argument("--reward-noise", type=float, default=0.05)
    parser.add_argument(
        "--corruption-selection",
        choices=["dense_support", "random_global", "random_trajectory"],
        default="dense_support",
        help="random_global samples corrupted transitions across the whole batch.",
    )
    parser.add_argument(
        "--reward-corruption",
        choices=[
            "quantile_gaussian",
            "additive_shift",
            "symmetric_shift",
            "uniform_replacement",
            "none",
        ],
        default="quantile_gaussian",
    )
    parser.add_argument("--support-k", type=int, default=20)
    parser.add_argument(
        "--support-score-npz",
        type=Path,
        default=None,
        help="Optional pre-corruption support artifact containing design_support_score.",
    )
    parser.add_argument(
        "--support-features",
        choices=["state_action", "state", "action"],
        default="state_action",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--placement-seed",
        type=int,
        default=None,
        help="Optional RNG seed for rare/corrupt index selection.",
    )
    parser.add_argument(
        "--perturbation-seed",
        type=int,
        default=None,
        help="Optional independent RNG seed for corruption magnitudes/noise.",
    )
    args = parser.parse_args()

    data = load_npz_dict(str(args.input))
    precomputed_support = None
    support_estimator = "projected_knn"
    if args.support_score_npz is not None:
        support_artifact = load_npz_dict(str(args.support_score_npz))
        precomputed_support = support_artifact["design_support_score"]
        support_estimator = str(
            np.asarray(
                support_artifact.get(
                    "support_estimator", np.asarray("precomputed_unknown")
                )
            ).item()
        )
    corrupted, labels = make_support_corruption(
        data,
        rare_frac=args.rare_frac,
        dense_corrupt_frac=args.dense_corrupt_frac,
        rare_support_q=args.rare_support_q,
        dense_support_q=args.dense_support_q,
        action_flip=args.action_flip,
        action_corruption=args.action_corruption,
        local_action_neighbors=args.local_action_neighbors,
        action_noise=args.action_noise,
        reward_boost=args.reward_boost,
        reward_noise=args.reward_noise,
        reward_corruption=args.reward_corruption,
        corruption_selection=args.corruption_selection,
        support_k=args.support_k,
        support_feature_mode=args.support_features,
        seed=args.seed,
        placement_seed=args.placement_seed,
        perturbation_seed=args.perturbation_seed,
        precomputed_support=precomputed_support,
        support_estimator=support_estimator,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.labels_out.parent.mkdir(parents=True, exist_ok=True)
    save_npz_dict(str(args.out), corrupted)
    save_npz_dict(str(args.labels_out), labels_to_dict(labels))
    print(f"wrote {args.out}")
    print(f"wrote {args.labels_out}")


if __name__ == "__main__":
    main()
