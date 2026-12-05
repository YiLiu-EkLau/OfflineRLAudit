"""Audit user-provided score vectors using NumPy, with strict JSON output.

Run from a checkout with the package dependencies installed:
    python examples/audit_scores.py --demo --out audit.json
    python examples/audit_scores.py --input scores.npz --out audit.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.api import (
    DEFAULT_BUDGETS, DEFAULT_FIR_TARGETS, DEFAULT_RECALL_TARGETS, detector_report,
)


def demo_arrays() -> dict[str, np.ndarray]:
    """Small illustrative inputs; replace these with your own aligned arrays."""
    return {
        "score": np.array([0.9, 0.7, 0.2, 0.1]),
        "is_rare": np.array([True, False, True, False]),
        "is_dense": np.array([False, True, False, True]),
        "is_corrupt": np.array([False, True, False, False]),
    }


def require_arrays(arrays: dict[str, np.ndarray]) -> None:
    """Check NPZ field names; the public API validates the array contents."""
    required = ("score", "is_rare", "is_dense", "is_corrupt")
    missing = [name for name in required if name not in arrays]
    if missing:
        raise ValueError("missing required arrays: " + ", ".join(missing))


def json_safe(value):
    """Represent unavailable metrics as JSON null, including empty matches."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use four illustrative rows")
    source.add_argument("--input", type=Path, help="NPZ file containing aligned arrays")
    parser.add_argument("--out", type=Path, help="Write JSON here; otherwise print it")
    parser.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--fir-targets", type=float, nargs="+", default=DEFAULT_FIR_TARGETS)
    parser.add_argument("--recall-targets", type=float, nargs="+", default=DEFAULT_RECALL_TARGETS)
    parser.add_argument("--caliper", type=float, default=0.02,
                        help="Maximum gap in support_score units (default: 0.02)")
    args = parser.parse_args()

    try:
        if args.demo:
            arrays = demo_arrays()
        else:
            with np.load(args.input, allow_pickle=False) as data:
                names = ("score", "is_rare", "is_dense", "is_corrupt", "support_score")
                arrays = {name: data[name] for name in names if name in data.files}
        require_arrays(arrays)
        matching = {}
        if "support_score" in arrays:
            matching = {
                "support_score": arrays["support_score"],
                "support_match_mode": "caliper",
            }
        report = detector_report(
            {"user_score": arrays["score"]},
            is_rare=arrays["is_rare"],
            is_corrupt=arrays["is_corrupt"],
            is_dense=arrays["is_dense"],
            budgets=args.budgets, fir_targets=args.fir_targets,
            recall_targets=args.recall_targets,
            support_match_caliper=args.caliper,
            **matching,
        )
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    # detector_report includes operating_audit by default, with exact-budget
    # frontier and fixed-FIR / fixed-recall metrics nested under each score.
    output = {
        "n_rows": int(len(arrays["score"])),
        "score_direction": "higher_is_more_likely_to_be_flagged",
        "support_matching": {
            "enabled": bool(matching),
            "mode": "caliper" if matching else None,
            "caliper": args.caliper if matching else None,
            "source": "input.support_score" if matching else None,
        },
        "report": report,
    }
    rendered = json.dumps(json_safe(output), indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        frontier = report["user_score"]["operating_audit"]["budget_frontier"]
        point = frontier.get("0.12", next(iter(frontier.values())))
        print(f"Wrote {args.out}")
        print(
            f"At budget {point['budget']:.2f}: "
            f"rare_clean_fir={point['rare_clean_fir']:.6g}, "
            f"dense_corrupt_recall={point['dense_corrupt_recall']:.6g}"
        )
        if matching:
            matched = report["user_score"]["matched_support_rare_n"]
            print(f"Support matching: caliper={args.caliper:g}, matched_pairs={int(matched)}")


if __name__ == "__main__":
    main()
