"""Cluster-aware descriptive inference for the frozen reward-placement control.

Detector seeds are averaged within each task x corruption-seed cluster.
The t intervals summarize variation across the nine fixed task/corruption-seed
clusters.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t


METRICS = {
    "corruption_auc": "aggregate corruption AUC",
    "rare_clean_fpr": "REC false-intervention rate",
    "dense_corrupt_recall": "DEC intervention recall",
    "matched_support_rare_dense_auc": "MCC pooled AUC",
    "critical_error": "critical error",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--aggregate",
        type=Path,
        default=Path("results/reward_control_summary.json"),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/cluster_inference.json"),
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("results/cluster_inference.md"),
    )
    args = parser.parse_args()

    payload = json.loads(args.aggregate.read_text(encoding="utf-8"))
    rows = [
        row for row in payload["placement_pairs"]
        if row["method"] == "conditional_residual"
    ]
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], int(row["cseed"]))].append(row)
    if len(grouped) != 9 or any(len(group) != 3 for group in grouped.values()):
        raise AssertionError("expected 9 task x corruption-seed clusters with 3 detector seeds each")

    result = {}
    for metric, label in METRICS.items():
        key = "delta_" + metric
        values = np.asarray(
            [np.mean([row[key] for row in grouped[cluster]]) for cluster in sorted(grouped)],
            dtype=np.float64,
        )
        n = len(values)
        mean = float(values.mean())
        sd = float(values.std(ddof=1))
        half = float(t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))
        result[metric] = {
            "label": label,
            "n_clusters": n,
            "mean": mean,
            "sd_across_clusters": sd,
            "t95_ci": [mean - half, mean + half],
            "positive_clusters": int((values > 0).sum()),
            "negative_clusters": int((values < 0).sum()),
            "zero_clusters": int((values == 0).sum()),
            "cluster_values": values.tolist(),
        }

    output = {
        "estimand": "conditional residual: density-enriched minus random-global placement",
        "cluster": "task x corruption seed; 3 detector seeds averaged within cluster",
        "scope": "nine paired task/corruption-seed clusters",
        "metrics": result,
    }
    args.json_out.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Cluster-aware reward-placement summary",
        "",
        "Detector seeds are averaged within each task x corruption-seed cluster.",
        "The 95% t intervals summarize variation across the nine fixed",
        "task/corruption-seed clusters.",
        "",
        "| metric | mean | 95% t interval | positive / negative clusters |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        cell = result[metric]
        lo, hi = cell["t95_ci"]
        lines.append(
            f'| {cell["label"]} | {cell["mean"]:+.5f} | '
            f'[{lo:+.5f}, {hi:+.5f}] | '
            f'{cell["positive_clusters"]} / {cell["negative_clusters"]} |'
        )
    lines.extend(
        [
            "",
            "Positive changes favor aggregate AUC and DEC recall, but indicate harm",
            "for REC false intervention and critical error. MCC AUC is a ranking",
            "diagnostic rather than a signed utility objective.",
        ]
    )
    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
