import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PATTERN = re.compile(
    r"(?P<task>hopper|halfcheetah|walker2d)_100k_"
    r"(?P<placement>dense_support|random_global)_"
    r"(?P<family>symmetric_shift|additive_shift)_"
    r"(?P<severity>\d+p\d+)_c(?P<cseed>\d+)_p\d+_u\d+_diag_s(?P<dseed>\d+)\.json"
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


def mean_sd(values):
    x = np.asarray(values, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n": len(x)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.directory.glob("*.json")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["protocol_audit"]["protocol_valid"], path
        meta = match.groupdict()
        meta["severity"] = float(meta["severity"].replace("p", "."))
        meta["cseed"] = int(meta["cseed"])
        meta["dseed"] = int(meta["dseed"])
        for method in METHODS:
            compact = payload["compact"][method]
            row = dict(meta, method=method)
            row.update({key: float(compact[key]) for key in METRICS})
            row["critical_error"] = row["rare_clean_fpr"] + 1.0 - row["dense_corrupt_recall"]
            rows.append(row)
    assert len(rows) == 198, len(rows)

    placement_pairs = []
    index = {
        (r["task"], r["placement"], r["family"], r["severity"], r["cseed"], r["dseed"], r["method"]): r
        for r in rows
    }
    for task in ("hopper", "halfcheetah", "walker2d"):
        for cseed in (2026, 2027, 2028):
            for dseed in (0, 1, 2):
                for method in METHODS:
                    dense = index[(task, "dense_support", "symmetric_shift", 0.1, cseed, dseed, method)]
                    random = index[(task, "random_global", "symmetric_shift", 0.1, cseed, dseed, method)]
                    item = {"task": task, "cseed": cseed, "dseed": dseed, "method": method}
                    for metric in METRICS + ("critical_error",):
                        item[f"delta_{metric}"] = dense[metric] - random[metric]
                    placement_pairs.append(item)

    placement_summary = {}
    for method in METHODS:
        subset = [r for r in placement_pairs if r["method"] == method]
        placement_summary[method] = {}
        for metric in METRICS + ("critical_error",):
            values = [r[f"delta_{metric}"] for r in subset]
            placement_summary[method][metric] = {
                **mean_sd(values),
                "positive": int(np.sum(np.asarray(values) > 0)),
                "negative": int(np.sum(np.asarray(values) < 0)),
            }
        placement_summary[method]["by_task"] = {}
        for task in ("hopper", "halfcheetah", "walker2d"):
            task_rows = [r for r in subset if r["task"] == task]
            placement_summary[method]["by_task"][task] = {
                metric: mean_sd([r[f"delta_{metric}"] for r in task_rows])
                for metric in METRICS + ("critical_error",)
            }
        clusters = []
        for task in ("hopper", "halfcheetah", "walker2d"):
            for cseed in (2026, 2027, 2028):
                cells = [r for r in subset if r["task"] == task and r["cseed"] == cseed]
                clusters.append({
                    "task": task,
                    "cseed": cseed,
                    **{
                        f"delta_{metric}": float(np.mean([r[f"delta_{metric}"] for r in cells]))
                        for metric in METRICS + ("critical_error",)
                    },
                })
        placement_summary[method]["clustered_task_corruption_seed"] = {
            metric: mean_sd([r[f"delta_{metric}"] for r in clusters])
            for metric in METRICS + ("critical_error",)
        }

    severity_summary = defaultdict(dict)
    for task in ("hopper", "halfcheetah", "walker2d"):
        for family in ("symmetric_shift", "additive_shift"):
            for severity in (0.1, 0.3, 0.5):
                for method in METHODS:
                    subset = [
                        r for r in rows
                        if r["task"] == task
                        and r["placement"] == "dense_support"
                        and r["family"] == family
                        and r["severity"] == severity
                        and r["cseed"] == 2026
                        and r["method"] == method
                    ]
                    severity_summary[f"{task}/{family}/{severity}"][method] = {
                        metric: mean_sd([r[metric] for r in subset])
                        for metric in METRICS + ("critical_error",)
                    }

    conditional_gain = {}
    for task in ("hopper", "halfcheetah", "walker2d"):
        for family in ("symmetric_shift", "additive_shift"):
            for severity in (0.1, 0.3, 0.5):
                gains = defaultdict(list)
                for dseed in (0, 1, 2):
                    raw = index[(task, "dense_support", family, severity, 2026, dseed, "raw_residual")]
                    cond = index[(task, "dense_support", family, severity, 2026, dseed, "conditional_residual")]
                    for metric in METRICS + ("critical_error",):
                        gains[metric].append(cond[metric] - raw[metric])
                conditional_gain[f"{task}/{family}/{severity}"] = {
                    metric: mean_sd(values) for metric, values in gains.items()
                }

    conditional_gain_by_placement = {}
    for placement in ("dense_support", "random_global"):
        gains = defaultdict(list)
        for task in ("hopper", "halfcheetah", "walker2d"):
            for cseed in (2026, 2027, 2028):
                for dseed in (0, 1, 2):
                    raw = index[(task, placement, "symmetric_shift", 0.1, cseed, dseed, "raw_residual")]
                    cond = index[(task, placement, "symmetric_shift", 0.1, cseed, dseed, "conditional_residual")]
                    for metric in METRICS + ("critical_error",):
                        gains[metric].append(cond[metric] - raw[metric])
        conditional_gain_by_placement[placement] = {
            metric: {**mean_sd(values), "positive": int(np.sum(np.asarray(values) > 0))}
            for metric, values in gains.items()
        }

    severity_macro = {}
    for family in ("symmetric_shift", "additive_shift"):
        for severity in (0.1, 0.3, 0.5):
            for method in METHODS:
                subset = [
                    r for r in rows
                    if r["placement"] == "dense_support"
                    and r["family"] == family
                    and r["severity"] == severity
                    and r["cseed"] == 2026
                    and r["method"] == method
                ]
                severity_macro[f"{family}/{severity}/{method}"] = {
                    metric: mean_sd([r[metric] for r in subset])
                    for metric in METRICS + ("critical_error",)
                }

    output = {
        "n_json": len(rows) // 2,
        "n_method_rows": len(rows),
        "placement_summary_dense_minus_random": placement_summary,
        "placement_pairs": placement_pairs,
        "severity_summary": dict(severity_summary),
        "severity_macro": severity_macro,
        "conditional_minus_raw": conditional_gain,
        "conditional_minus_raw_by_placement": conditional_gain_by_placement,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(placement_summary, indent=2))


if __name__ == "__main__":
    main()
