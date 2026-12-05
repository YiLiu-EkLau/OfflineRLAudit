"""Fit a pre-corruption cross-fitted behavior-action NLL support view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.detectors import crossfit_behavior_action_nll
from score_iql_bench.npz_corruption import load_npz_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=270720)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data = load_npz_dict(str(args.input))
    score = crossfit_behavior_action_nll(
        data["observations"],
        data["actions"],
        folds=args.folds,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        design_support_score=score.astype(np.float32),
        support_estimator=np.asarray("crossfit_behavior_action_nll"),
        support_folds=np.asarray(args.folds, dtype=np.int64),
        support_epochs=np.asarray(args.epochs, dtype=np.int64),
        support_seed=np.asarray(args.seed, dtype=np.int64),
        source_dataset=np.asarray(str(args.input)),
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "n": len(score),
                "min": float(score.min()),
                "median": float(np.median(score)),
                "max": float(score.max()),
                "estimator": "crossfit_behavior_action_nll",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
