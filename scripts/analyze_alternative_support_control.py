"""Summarize the cross-fitted behavior-NLL placement control."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PATTERN = re.compile(
    r"(?P<task>hopper|halfcheetah|walker2d)_100k_"
    r"(?P<placement>dense_support|random_global)_symmetric_shift_0p1_"
    r"c(?P<cseed>\d+)_p\d+_u\d+_diag_s(?P<dseed>\d+)\.json"
)
METHODS = ("raw_residual", "conditional_residual")
METRICS = (
    "corruption_auc",
    "rare_clean_fpr",
    "dense_corrupt_recall",
    "matched_support_rare_dense_auc",
    "matched_support_paired_concordance",
    "matched_support_dense_recall_at_rare_fpr_25",
)


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "n": len(values),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = {}
    strict_records = defaultdict(dict)
    valid = 0
    for path in sorted(args.directory.glob("*_diag_s*.json")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        meta = match.groupdict()
        task, placement = meta["task"], meta["placement"]
        cseed, dseed = int(meta["cseed"]), int(meta["dseed"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not payload["protocol_audit"]["protocol_valid"]:
            raise AssertionError(path)
        if payload.get("design_support_estimator") != "crossfit_behavior_action_nll":
            raise AssertionError(f"wrong estimator in {path}")
        valid += 1
        for method in METHODS:
            cell = payload["compact"][method]
            records[(task, placement, cseed, dseed, method)] = {
                **{metric: float(cell[metric]) for metric in METRICS},
                "critical_error": float(cell["rare_clean_fpr"] + 1.0 - cell["dense_corrupt_recall"]),
            }
        for grid_key, grid in payload["strict_strata_sensitivity"].items():
            for method in METHODS:
                cell = grid["report"][method]
                strict_records[(task, placement, cseed, dseed, method)][grid_key] = {
                    "rare_clean_fpr": float(cell["rare_clean_fpr"]),
                    "dense_corrupt_recall": float(cell["dense_corrupt_recall"]),
                    "critical_error": float(cell["rare_clean_fpr"] + 1.0 - cell["dense_corrupt_recall"]),
                    "rare_threshold_band_mass": float(grid["rare_threshold_band_mass"]),
                    "dense_threshold_band_mass": float(grid["dense_threshold_band_mass"]),
                }
    if valid != 54:
        raise AssertionError(f"expected 54 valid diagnostics, found {valid}")

    deltas = {method: defaultdict(list) for method in METHODS}
    strict_deltas = {method: defaultdict(lambda: defaultdict(list)) for method in METHODS}
    clusters = {method: defaultdict(lambda: defaultdict(list)) for method in METHODS}
    for task in ("hopper", "halfcheetah", "walker2d"):
        for cseed in (2026, 2027, 2028):
            for dseed in (0, 1, 2):
                for method in METHODS:
                    dense = records[(task, "dense_support", cseed, dseed, method)]
                    random = records[(task, "random_global", cseed, dseed, method)]
                    for metric in METRICS + ("critical_error",):
                        delta = dense[metric] - random[metric]
                        deltas[method][metric].append(delta)
                        clusters[method][(task, cseed)][metric].append(delta)
                    dense_grid = strict_records[(task, "dense_support", cseed, dseed, method)]
                    random_grid = strict_records[(task, "random_global", cseed, dseed, method)]
                    for grid_key in dense_grid:
                        for metric in ("rare_clean_fpr", "dense_corrupt_recall", "critical_error"):
                            strict_deltas[method][grid_key][metric].append(
                                dense_grid[grid_key][metric] - random_grid[grid_key][metric]
                            )

    output = {
        "n_valid_diagnostics": valid,
        "support_estimator": "crossfit_behavior_action_nll",
        "placement_summary_dense_minus_random": {},
        "strict_strata_dense_minus_random": {},
    }
    for method in METHODS:
        output["placement_summary_dense_minus_random"][method] = {
            metric: summary(values) for metric, values in deltas[method].items()
        }
        output["placement_summary_dense_minus_random"][method]["clustered"] = {
            metric: summary(
                [np.mean(cluster_metrics[metric]) for cluster_metrics in clusters[method].values()]
            )
            for metric in METRICS + ("critical_error",)
        }
        output["strict_strata_dense_minus_random"][method] = {
            grid_key: {metric: summary(values) for metric, values in metrics.items()}
            for grid_key, metrics in strict_deltas[method].items()
        }
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["placement_summary_dense_minus_random"], indent=2))


if __name__ == "__main__":
    main()
