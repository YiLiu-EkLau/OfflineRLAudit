"""Summarize JSON records produced by run_checkpoint_theory_audit.py.

Pass a directory of checkpoint audits and --out for the summary JSON. Task names
come from each record's dataset, so both *_checkpoint_theory_audit.json and
{task}_s0.json filenames work. Other JSON summaries in the directory are ignored.

At ridge_multiplier=0.001 and shift_scale=1, average each metric over the
intervention replicates before calculating 100 * (after / before - 1). REC
removal compares rare_clean_fpr=0.75 with 0 at dense_corrupt_recall=0, for
rare_leverage and clean_probe_mse_rare_clean. DEC deletion compares
dense_corrupt_recall=1 with 0 at rare_clean_fpr=0, for clean_probe_mse_all.
corruption_displacement is the mean remaining parameter_displacement_norm at
complete DEC deletion (zero), rather than a percent change.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean


def summarize_record(payload: dict, path: Path) -> tuple[str, dict, dict]:
    dataset = str(payload.get("dataset", "")).replace("\\", "/").rsplit("/", 1)[-1]
    task_match = re.match(r"(halfcheetah|hopper|walker2d)(?:[_-]|$)", dataset)
    if task_match is None:
        raise ValueError(f"{path.name}: cannot identify task from dataset {dataset!r}")
    task = task_match.group(1)
    replicates = payload.get("replicates")
    if type(replicates) is not int or replicates < 1:
        raise ValueError(f"{path.name}: replicates must be a positive integer")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"{path.name}: missing rows array")

    def cell_mean(field: str, alpha: float, beta: float) -> float:
        filters = {
            "ridge_multiplier": 0.001,
            "shift_scale": 1.0,
            "rare_clean_fpr": alpha,
            "dense_corrupt_recall": beta,
        }
        cells = [row for row in rows if all(row.get(k) == v for k, v in filters.items())]
        observed = [row.get("replicate") for row in cells]
        if len(cells) != replicates or set(observed) != set(range(replicates)):
            raise ValueError(
                f"{path.name}: cell {filters} needs one row per replicate "
                f"0..{replicates - 1}; found {observed}"
            )
        values = [row.get(field) for row in cells]
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError(f"{path.name}: missing or non-finite {field} in cell {filters}")
        return mean(values)

    def percent_change(field: str, alpha: float, beta: float) -> float:
        baseline = cell_mean(field, 0.0, 0.0)
        if baseline == 0:
            raise ValueError(f"{path.name}: zero baseline for {field}")
        return 100.0 * (cell_mean(field, alpha, beta) / baseline - 1.0)

    rare = {
        "rare_direction_leverage": percent_change("rare_leverage", 0.75, 0.0),
        "rare_slice_clean_mse": percent_change("clean_probe_mse_rare_clean", 0.75, 0.0),
    }
    dense = {
        "corruption_displacement": cell_mean("parameter_displacement_norm", 0.0, 1.0),
        "all_slice_clean_mse": percent_change("clean_probe_mse_all", 0.0, 1.0),
    }
    return task, rare, dense


def summarize(directory: Path) -> dict:
    if not directory.is_dir():
        raise ValueError(f"input directory does not exist: {directory}")
    result = {
        "units": "percent change from the corresponding no-removal or no-deletion probe",
        "rare_clean_removal": {},
        "dense_corrupt_deletion": {},
    }
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            continue
        if (
            payload.get("audit_type") != "frozen_iql_posthoc_bellman_probe"
            and not path.name.endswith("_checkpoint_theory_audit.json")
        ):
            continue
        task, rare, dense = summarize_record(payload, path)
        if task in result["rare_clean_removal"]:
            raise ValueError(f"{path.name}: more than one checkpoint audit for {task}")
        result["rare_clean_removal"][task] = rare
        result["dense_corrupt_deletion"][task] = dense
    if not result["rare_clean_removal"]:
        raise ValueError(f"no checkpoint theory audits found in {directory}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("directory", type=Path, help="Directory containing checkpoint audit JSON records")
    parser.add_argument("--out", type=Path, required=True, help="Output summary JSON")
    args = parser.parse_args()
    try:
        result = summarize(args.directory)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Summarized tasks: " + ", ".join(result["rare_clean_removal"]))


if __name__ == "__main__":
    main()
