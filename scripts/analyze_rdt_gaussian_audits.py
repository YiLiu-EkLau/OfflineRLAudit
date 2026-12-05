"""Aggregate RDT Gaussian-weight attenuation audits over task/corruption cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.input_dir.glob("*_c*_seed*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        final_step = str(payload["steps"])
        checkpoint = payload["checkpoints"][final_step]
        for head in ("action_attenuation", "reward_attenuation"):
            metric = checkpoint[head]
            rec_fir = float(metric["rare_clean_fpr"])
            dec_recall = float(metric["dense_corrupt_recall"])
            rows.append({
                "file": path.name,
                "head": head,
                "task": path.name.split("_c", 1)[0],
                "auc": float(metric["corruption_auc"]),
                "rec_fir": rec_fir,
                "dec_recall": dec_recall,
                "critical_error": float(metric.get("critical_error", rec_fir + 1.0 - dec_recall)),
                "mcc_auc": metric.get("matched_support_rare_dense_auc"),
                "paired_concordance": metric.get("matched_support_paired_concordance"),
                "dec_recall_at_rec_fir_10": metric["operating_audit"]["fixed_rare_clean_fir"]["0.10"]["dense_corrupt_recall"],
                "rec_fir_at_dec_recall_50": metric["operating_audit"]["fixed_dense_corrupt_recall"]["0.50"]["rare_clean_fir"],
                "largest_tie_fraction": metric["operating_audit"]["largest_tie_fraction"],
            })

    summary = {"n_files": len({row["file"] for row in rows}), "rows": rows, "heads": {}}
    for head in ("action_attenuation", "reward_attenuation"):
        selected = [row for row in rows if row["head"] == head]
        aggregate = {
            key: float(np.mean([row[key] for row in selected if row[key] is not None]))
            for key in (
                "auc", "rec_fir", "dec_recall", "critical_error", "mcc_auc",
                "paired_concordance", "dec_recall_at_rec_fir_10",
                "rec_fir_at_dec_recall_50", "largest_tie_fraction",
            )
        } if selected else {}
        if selected:
            aggregate["sample_sd"] = {
                key: float(np.std([row[key] for row in selected if row[key] is not None], ddof=1))
                for key in (
                    "auc", "rec_fir", "dec_recall", "critical_error", "mcc_auc",
                    "paired_concordance", "dec_recall_at_rec_fir_10",
                    "rec_fir_at_dec_recall_50",
                )
            }
            aggregate["rec_fir_exceeds_dec_recall_cells"] = int(sum(
                row["rec_fir"] > row["dec_recall"] for row in selected
            ))
            aggregate["by_task"] = {
                task: {
                    key: float(np.mean([row[key] for row in selected if row["task"] == task]))
                    for key in ("auc", "rec_fir", "dec_recall", "critical_error", "mcc_auc")
                }
                for task in sorted({row["task"] for row in selected})
            }
        summary["heads"][head] = aggregate

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["heads"], indent=2))


if __name__ == "__main__":
    main()
