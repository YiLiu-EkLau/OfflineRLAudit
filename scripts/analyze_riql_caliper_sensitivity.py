#!/usr/bin/env python
"""Re-audit saved RIQL scores over a support-caliper grid without inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_iql_bench.detectors import detector_report, matching_balance_report


SCORES = (
    "riql_abs_td",
    "riql_huber_clipping_activation",
    "riql_huber_relative_attenuation",
    "riql_huber_gradient_reduction",
    "riql_final_layer_gradient_attenuation",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--calipers", type=float, nargs="+", default=(0.0025, 0.005, 0.01, 0.02)
    )
    args = parser.parse_args()

    data = np.load(args.scores)
    support = np.asarray(data["support"])
    is_rare = np.asarray(data["is_rare"], dtype=bool)
    is_dense = np.asarray(data["is_dense"], dtype=bool)
    is_corrupt = np.asarray(data["is_corrupt"], dtype=bool)
    rare_clean = is_rare & ~is_corrupt
    dense_corrupt = is_dense & is_corrupt
    scores = {name: np.asarray(data[name]) for name in SCORES}

    output = {"scores": str(args.scores), "n": int(len(support)), "calipers": {}}
    for caliper in args.calipers:
        report = detector_report(
            scores,
            is_rare,
            is_corrupt,
            is_dense,
            support_score=support,
            support_match_mode="caliper",
            support_match_caliper=caliper,
            include_operating_audit=False,
        )
        balance = matching_balance_report(
            support,
            rare_clean,
            dense_corrupt,
            caliper=caliper,
        )
        output["calipers"][f"{caliper:g}"] = {
            "matching_balance": balance,
            "scores": {
                name: {
                    "mcc_auc": report[name].get(
                        "matched_support_rare_dense_auc", float("nan")
                    ),
                    "mcc_paired_concordance": report[name].get(
                        "matched_support_paired_concordance", float("nan")
                    ),
                    "matched_pair_n": report[name].get("matched_support_rare_n", 0),
                }
                for name in SCORES
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["calipers"], indent=2))


if __name__ == "__main__":
    main()
