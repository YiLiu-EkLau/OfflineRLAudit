"""Aggregate clean-frozen/shared/arm-wise calibration placement deltas."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PATTERN = re.compile(r"(?P<task>hopper|halfcheetah|walker2d)_c(?P<cseed>\d+)_s(?P<dseed>\d+)\.json")


def summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
        "positive": int(np.sum(array > 0)),
        "negative": int(np.sum(array < 0)),
        "n": int(len(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cells = []
    for path in sorted(args.directory.glob("*.json")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not all(arm["protocol_valid"] for arm in payload["arms"].values()):
            raise RuntimeError(f"invalid pair: {path}")
        cells.append({
            "task": match["task"],
            "cseed": int(match["cseed"]),
            "dseed": int(match["dseed"]),
            "delta": payload["delta_dense_minus_random"],
        })
    if len(cells) != 27:
        raise RuntimeError(f"expected 27 paired cells, found {len(cells)}")

    clusters = []
    for task in ("hopper", "halfcheetah", "walker2d"):
        for cseed in (2026, 2027, 2028):
            repeats = [cell for cell in cells if cell["task"] == task and cell["cseed"] == cseed]
            cluster = {"task": task, "cseed": cseed, "delta": {}}
            for score in repeats[0]["delta"]:
                cluster["delta"][score] = {
                    metric: float(np.mean([cell["delta"][score][metric] for cell in repeats]))
                    for metric in repeats[0]["delta"][score]
                }
            clusters.append(cluster)

    aggregate = defaultdict(dict)
    for score in clusters[0]["delta"]:
        for metric in clusters[0]["delta"][score]:
            aggregate[score][metric] = summary(
                [cluster["delta"][score][metric] for cluster in clusters]
            )
        aggregate[score]["by_task"] = {
            task: {
                metric: float(np.mean([
                    cluster["delta"][score][metric]
                    for cluster in clusters if cluster["task"] == task
                ]))
                for metric in clusters[0]["delta"][score]
            }
            for task in ("hopper", "halfcheetah", "walker2d")
        }
    output = {"cell_n": len(cells), "cluster_n": len(clusters), "aggregate": aggregate, "clusters": clusters}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
