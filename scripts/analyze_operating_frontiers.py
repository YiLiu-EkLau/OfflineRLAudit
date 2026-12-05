"""Aggregate paired placement frontiers with task-corruption cluster intervals."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PATTERN = re.compile(
    r"(?P<task>hopper|halfcheetah|walker2d)_100k_"
    r"(?P<placement>dense_support|random_global)_.*_c(?P<cseed>\d+)_.*_diag_s(?P<dseed>\d+)\.json$"
)


def bootstrap_interval(values: np.ndarray, seed: int, draws: int = 20_000) -> dict:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": [float(x) for x in np.quantile(means, (0.025, 0.975))],
        "positive_clusters": int(np.sum(values > 0)),
        "negative_clusters": int(np.sum(values < 0)),
        "cluster_n": int(len(values)),
        "cluster_values": [float(x) for x in values],
    }


def flatten_operating(metrics: dict) -> dict:
    audit = metrics["operating_audit"]
    flat = {}
    for budget, point in audit["budget_frontier"].items():
        for key in ("rare_clean_fir", "dense_corrupt_recall", "critical_error"):
            flat[f"budget_{budget}/{key}"] = float(point[key])
        for weight, value in point["critical_error_lambda"].items():
            flat[f"budget_{budget}/critical_error_lambda_{weight}"] = float(value)
    for target, point in audit["fixed_rare_clean_fir"].items():
        flat[f"fixed_fir_{target}/dense_corrupt_recall"] = float(point["dense_corrupt_recall"])
    for target, point in audit["fixed_dense_corrupt_recall"].items():
        flat[f"fixed_recall_{target}/rare_clean_fir"] = float(point["rare_clean_fir"])
    return flat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--score", default="conditional_residual")
    parser.add_argument("--paired-calibration", action="store_true",
                        help="Read paired records from run_shared_calibration_pair.py.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=270722)
    args = parser.parse_args()

    cells = defaultdict(lambda: defaultdict(list))
    balance = {}
    if args.paired_calibration:
        paired_pattern = re.compile(r"(?P<task>hopper|halfcheetah|walker2d)_c(?P<cseed>\d+)_s(?P<dseed>\d+)\.json$")
        for path in sorted(args.directory.glob("*_c*_s*.json")):
            match = paired_pattern.fullmatch(path.name)
            if not match:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            cluster = (match["task"], int(match["cseed"]))
            for placement in ("dense_support", "random_global"):
                arm = payload["arms"][placement]
                if not arm["protocol_valid"]:
                    raise ValueError(f"invalid placement cell: {path}, {placement}")
                cells[cluster][placement].append(flatten_operating(arm["scores"][args.score]))
    else:
        for path in sorted(args.directory.glob("*_diag_s*.json")):
            match = PATTERN.match(path.name)
            if not match:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not payload["protocol_audit"]["protocol_valid"]:
                raise RuntimeError(f"invalid protocol cell: {path}")
            score = args.score
            if score not in payload["report"]:
                raise KeyError(f"{score} missing from {path}")
            cluster = (match["task"], int(match["cseed"]))
            cells[cluster][match["placement"]].append(flatten_operating(payload["report"][score]))
            if match["placement"] == "dense_support":
                balance[(cluster, int(match["dseed"]))] = payload.get("matching_balance", {})

    if not cells:
        raise ValueError(f"no matching run records in {args.directory}")

    cluster_deltas = defaultdict(list)
    cluster_records = []
    for cluster in sorted(cells):
        arms = cells[cluster]
        if set(arms) != {"dense_support", "random_global"}:
            raise RuntimeError(f"unpaired cluster: {cluster}")
        dense = {k: np.mean([x[k] for x in arms["dense_support"]]) for k in arms["dense_support"][0]}
        random = {k: np.mean([x[k] for x in arms["random_global"]]) for k in arms["random_global"][0]}
        delta = {k: float(dense[k] - random[k]) for k in dense}
        for key, value in delta.items():
            cluster_deltas[key].append(value)
        cluster_records.append({"task": cluster[0], "corruption_seed": cluster[1], "delta": delta})

    summary = {
        key: bootstrap_interval(np.asarray(values), args.bootstrap_seed + i)
        for i, (key, values) in enumerate(sorted(cluster_deltas.items()))
    }
    balance_records = [x for x in balance.values() if x]
    balance_summary = {}
    if balance_records:
        scalar_paths = {
            "matched_pair_n": ("matched_pair_n",),
            "rare_retained": ("rare_clean_retained_fraction",),
            "dense_retained": ("dense_corrupt_retained_fraction",),
            "support_smd_after": ("support_after", "smd"),
            "support_ks_after": ("support_after", "ks"),
            "state_max_abs_smd": ("covariates_after", "state", "max_abs_smd"),
            "clean_reward_smd": ("covariates_after", "clean_reward", "smd"),
            "trajectory_ks": ("covariates_after", "trajectory_fraction", "ks"),
        }
        for name, path in scalar_paths.items():
            vals = []
            for record in balance_records:
                value = record
                for part in path:
                    value = value[part]
                vals.append(float(value))
            balance_summary[name] = {
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    output = {
        "score": args.score,
        "paired_cluster_n": len(cluster_records),
        "cluster_definition": "task x corruption seed; detector seeds averaged within arm",
        "interval": "percentile cluster bootstrap",
        "summary": summary,
        "clusters": cluster_records,
        "matching_balance_dense_arm": balance_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"paired_cluster_n": len(cluster_records), "score": args.score}, indent=2))


if __name__ == "__main__":
    main()
