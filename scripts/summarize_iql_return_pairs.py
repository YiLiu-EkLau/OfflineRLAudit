import argparse
import json
from pathlib import Path

import numpy as np


def load_curve(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    evaluations = payload["evaluations"]
    return {
        int(item["step"]): float(item["return"])
        for item in evaluations
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", nargs="+", type=Path, required=True)
    parser.add_argument("--corrupt", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.clean) != len(args.corrupt):
        raise SystemExit("--clean and --corrupt must contain the same number of paired seeds")

    rows = []
    for seed, (clean_path, corrupt_path) in enumerate(zip(args.clean, args.corrupt)):
        clean = load_curve(clean_path)
        corrupt = load_curve(corrupt_path)
        steps = sorted(set(clean) & set(corrupt))
        if not steps:
            raise SystemExit(f"no common evaluation steps: {clean_path} vs {corrupt_path}")
        clean_values = np.asarray([clean[step] for step in steps], dtype=np.float64)
        corrupt_values = np.asarray([corrupt[step] for step in steps], dtype=np.float64)
        rows.append(
            {
                "seed_index": seed,
                "steps": steps,
                "clean_checkpoint_mean": float(clean_values.mean()),
                "corrupt_checkpoint_mean": float(corrupt_values.mean()),
                "checkpoint_mean_delta": float((corrupt_values - clean_values).mean()),
                "clean_final": float(clean_values[-1]),
                "corrupt_final": float(corrupt_values[-1]),
                "final_delta": float(corrupt_values[-1] - clean_values[-1]),
            }
        )

    mean_deltas = np.asarray([row["checkpoint_mean_delta"] for row in rows])
    final_deltas = np.asarray([row["final_delta"] for row in rows])
    summary = {
        "paired_seeds": len(rows),
        "checkpoint_mean_delta_mean": float(mean_deltas.mean()),
        "checkpoint_mean_delta_std": float(mean_deltas.std(ddof=1)) if len(rows) > 1 else 0.0,
        "checkpoint_mean_degraded_seeds": int((mean_deltas < 0).sum()),
        "final_delta_mean": float(final_deltas.mean()),
        "final_delta_std": float(final_deltas.std(ddof=1)) if len(rows) > 1 else 0.0,
        "final_degraded_seeds": int((final_deltas < 0).sum()),
    }
    payload = {"summary": summary, "pairs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
