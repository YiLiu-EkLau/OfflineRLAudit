"""Build absolute arm-level metrics for the paper's central calibration table."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


SHARED_RE = re.compile(r"(?P<task>halfcheetah|hopper|walker2d)_c(?P<cseed>\d+)_s(?P<dseed>\d+)\.json")
ACTION_RE = re.compile(
    r"(?P<task>halfcheetah|hopper|walker2d)_100k_(?P<arm>dense_support|random_global)_"
    r"local_action_permute_c(?P<cseed>\d+)_p\d+_u\d+_diag_s(?P<dseed>\d+)\.json"
)
METRICS = ("corruption_auc", "rare_clean_fpr", "dense_corrupt_recall", "critical_error")


def score_values(report: dict) -> dict[str, float]:
    values = {key: float(report[key]) for key in METRICS if key in report}
    values.setdefault("critical_error", values["rare_clean_fpr"] + 1.0 - values["dense_corrupt_recall"])
    values["matched_pair_n"] = float(report.get("matched_support_rare_n", np.nan))
    return values


def cluster_rows(records: list[dict]) -> list[dict]:
    if not records:
        raise ValueError("no matching result files were found")
    output = []
    for task in ("halfcheetah", "hopper", "walker2d"):
        for cseed in (2026, 2027, 2028):
            selected = [r for r in records if r["task"] == task and r["cseed"] == cseed]
            row = {"task": task, "cseed": cseed, "arms": {}}
            for arm in ("random", "dense"):
                repeats = [r["values"] for r in selected if r["arm"] == arm]
                if len(repeats) != 3:
                    raise ValueError(
                        f"expected 3 detector repeats for {task}/c{cseed}/{arm}, "
                        f"found {len(repeats)}"
                    )
                row["arms"][arm] = {
                    key: float(np.mean([r[key] for r in repeats])) for key in repeats[0]
                }
            output.append(row)
    return output


def summarize(records: list[dict], interpretation: str) -> dict:
    clusters = cluster_rows(records)
    arms = {
        arm: {key: float(np.mean([c["arms"][arm][key] for c in clusters])) for key in METRICS}
        for arm in ("random", "dense")
    }
    delta = {
        key: float(np.mean([c["arms"]["dense"][key] - c["arms"]["random"][key] for c in clusters]))
        for key in METRICS
    }
    signs = {
        key: {
            "positive": int(sum(c["arms"]["dense"][key] > c["arms"]["random"][key] for c in clusters)),
            "negative": int(sum(c["arms"]["dense"][key] < c["arms"]["random"][key] for c in clusters)),
        }
        for key in METRICS
    }
    by_task = {}
    for task in ("halfcheetah", "hopper", "walker2d"):
        selected = [c for c in clusters if c["task"] == task]
        by_task[task] = {
            key: float(np.mean([c["arms"]["dense"][key] - c["arms"]["random"][key] for c in selected]))
            for key in METRICS
        }
    leave_one_task_out = {
        omitted: {
            key: float(np.mean([
                c["arms"]["dense"][key] - c["arms"]["random"][key]
                for c in clusters if c["task"] != omitted
            ]))
            for key in METRICS
        }
        for omitted in ("halfcheetah", "hopper", "walker2d")
    }
    return {
        "arms": arms,
        "delta": delta,
        "signs": signs,
        "cohort_n_by_arm": {
            arm: {
                "rare_clean_n": float(np.mean([r["rare_n"] for r in records if r["arm"] == arm])),
                "dense_corrupt_n": float(np.mean([r["dense_n"] for r in records if r["arm"] == arm])),
            }
            for arm in ("random", "dense")
        },
        "matched_pair_n_dense_arm": float(np.mean([
            c["arms"]["dense"]["matched_pair_n"] for c in clusters
        ])),
        "by_task_delta": by_task,
        "leave_one_task_out_delta": leave_one_task_out,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--action", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    shared_records: dict[str, list[dict]] = {name: [] for name in (
        "armwise_conditional", "shared_conditional", "clean_frozen_conditional", "raw_residual"
    )}
    for path in args.shared.glob("*.json"):
        match = SHARED_RE.fullmatch(path.name)
        if not match:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for arm_key, arm_name in (("random_global", "random"), ("dense_support", "dense")):
            arm = payload["arms"][arm_key]
            for score_name in shared_records:
                shared_records[score_name].append({
                    "task": match["task"], "cseed": int(match["cseed"]),
                    "dseed": int(match["dseed"]), "arm": arm_name,
                    "rare_n": arm["balance"]["rare_clean_n_before"],
                    "dense_n": arm["balance"]["dense_corrupt_n_before"],
                    "values": score_values(arm["scores"][score_name]),
                })

    action_records = []
    for path in args.action.glob("*_diag_s*.json"):
        match = ACTION_RE.fullmatch(path.name)
        if not match:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        report = payload["report"]["conditional_action_nll_response"]
        action_records.append({
            "task": match["task"], "cseed": int(match["cseed"]),
            "dseed": int(match["dseed"]),
            "arm": "dense" if match["arm"] == "dense_support" else "random",
            "rare_n": payload["matching_balance"]["rare_clean_n_before"],
            "dense_n": payload["matching_balance"]["dense_corrupt_n_before"],
            "values": score_values(report),
        })

    rows = {
        "armwise_conditional": summarize(shared_records["armwise_conditional"], "full pipeline reversal"),
        "shared_conditional": summarize(shared_records["shared_conditional"], "calibration-stable DEC miss"),
        "clean_frozen_conditional": summarize(shared_records["clean_frozen_conditional"], "calibration-stable DEC miss"),
        "raw_residual": summarize(shared_records["raw_residual"], "unconditioned control"),
        "action_corruption": summarize(action_records, "support-preserving action DEC miss"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
