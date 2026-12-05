"""Summarize frozen-IQL checkpoint theory audits."""

from __future__ import annotations

import glob
import json
import os

import numpy as np


def main() -> None:
    for path in glob.glob("results/raw/theory/*_checkpoint_theory_audit.json"):
        if os.path.getsize(path) == 0:
            continue
        data = json.load(open(path, encoding="utf-8"))
        rows = data["rows"]
        print(f"\n### {os.path.basename(path)}")
        print(
            "sizes",
            data["dataset_size_audited"],
            data["critical_train_counts"],
            data["critical_eval_counts"],
        )
        print("leverage_monotone", data["rare_leverage_monotone_fraction"])
        for ridge in (1e-4, 1e-3, 1e-2):
            cells = [
                item
                for item in data["oracle_crossover_quadratic_at_alpha_0"]
                if item["ridge_multiplier"] == ridge
            ]
            roots = [item["positive_crossover_scale"] for item in cells]
            print(
                "ridge",
                ridge,
                "roots",
                np.round(roots, 3).tolist(),
                "median",
                round(float(np.median(roots)), 3),
                "oracle_better_t1",
                [item["oracle_better_at_observed_scale_1"] for item in cells],
            )

        def mean(field: str, **filters: float) -> float:
            values = [
                item[field]
                for item in rows
                if all(item[key] == value for key, value in filters.items())
            ]
            return float(np.mean(values))

        print("alpha leverage and rare MSE @ ridge1e-3 beta0 t1")
        for alpha in (0.0, 0.25, 0.5, 0.75):
            filters = {
                "ridge_multiplier": 1e-3,
                "rare_clean_fpr": alpha,
                "dense_corrupt_recall": 0.0,
                "shift_scale": 1.0,
            }
            print(
                alpha,
                mean("rare_leverage", **filters),
                mean("clean_probe_mse_rare_clean", **filters),
            )
        print("beta displacement and all MSE @ ridge1e-3 alpha0 t1")
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            filters = {
                "ridge_multiplier": 1e-3,
                "rare_clean_fpr": 0.0,
                "dense_corrupt_recall": beta,
                "shift_scale": 1.0,
            }
            print(
                beta,
                mean("parameter_displacement_norm", **filters),
                mean("clean_probe_mse_all", **filters),
            )
        print(
            "best recall",
            {
                scale: cell["best_recall"]
                for scale, cell in data[
                    "best_recall_by_shift_scale_at_ridge_1e-3"
                ].items()
            },
        )


if __name__ == "__main__":
    main()
