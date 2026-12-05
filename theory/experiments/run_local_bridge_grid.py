"""Local synthetic validation of the coverage--bias Bellman bridge.

This experiment samples the sufficient statistics of one-step orthogonal
Bellman-regression datasets and compares empirical risk with its analytic value.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from theory.code.coverage_bias_bridge import (
    oracle_deletion_threshold,
    orthogonal_bellman_risk,
)


RESULT_DIR = Path("theory/results")


def oracle_crossover_grid(rng: np.random.Generator, trials: int) -> list[dict]:
    rows = []
    for n_dense in (50, 200):
        for n_corrupt in (10, 40, 100):
            for sigma in (0.5, 1.0):
                threshold = oracle_deletion_threshold(
                    n_dense, n_corrupt, sigma
                )["absolute_shift_threshold"]
                clean_error = rng.normal(
                    0.0, sigma / np.sqrt(n_dense), size=trials
                )
                corrupt_error = rng.normal(
                    0.0, sigma / np.sqrt(n_corrupt), size=trials
                )
                for ratio in (0.5, 0.9, 1.0, 1.1, 2.0):
                    shift = ratio * threshold
                    no_delete_error = (
                        n_dense * clean_error
                        + n_corrupt * (shift + corrupt_error)
                    ) / (n_dense + n_corrupt)
                    oracle_error = clean_error
                    empirical_gap = float(
                        np.mean(no_delete_error**2 - oracle_error**2)
                    )
                    paired = no_delete_error**2 - oracle_error**2
                    empirical_se = float(np.std(paired, ddof=1) / np.sqrt(trials))
                    no_delete = orthogonal_bellman_risk(
                        100, n_dense, n_corrupt, 0.0, 0.0, sigma, shift
                    )["dense_mse"]
                    oracle = orthogonal_bellman_risk(
                        100, n_dense, n_corrupt, 0.0, 1.0, sigma, shift
                    )["dense_mse"]
                    analytic_gap = no_delete - oracle
                    rows.append(
                        {
                            "n_dense": n_dense,
                            "n_corrupt": n_corrupt,
                            "sigma": sigma,
                            "shift_ratio": ratio,
                            "shift": shift,
                            "analytic_gap_no_minus_oracle": analytic_gap,
                            "empirical_gap_no_minus_oracle": empirical_gap,
                            "empirical_gap_se": empirical_se,
                            "predicted_oracle_better": analytic_gap > 0,
                            "empirical_oracle_better": empirical_gap > 0,
                        }
                    )
    return rows


def rare_fpr_grid(rng: np.random.Generator, trials: int) -> list[dict]:
    rows = []
    n_rare, sigma = 100, 1.0
    for alpha in (0.0, 0.1, 0.25, 0.5, 0.75):
        retained = int((1.0 - alpha) * n_rare)
        errors = rng.normal(0.0, sigma / np.sqrt(retained), size=trials)
        analytic = orthogonal_bellman_risk(
            n_rare, 200, 40, alpha, 1.0, sigma, 0.5
        )["rare_variance"]
        rows.append(
            {
                "rare_clean_fpr": alpha,
                "retained_rare": retained,
                "analytic_rare_mse": analytic,
                "empirical_rare_mse": float(np.mean(errors**2)),
            }
        )
    return rows


def partial_deletion_frontier(
    rng: np.random.Generator, trials: int
) -> list[dict]:
    rows = []
    n_dense, n_corrupt, sigma = 200, 40, 1.0
    threshold = oracle_deletion_threshold(
        n_dense, n_corrupt, sigma
    )["absolute_shift_threshold"]
    for ratio in (0.5, 1.0, 2.0):
        shift = ratio * threshold
        for retained_corrupt in range(0, n_corrupt + 1, 2):
            beta = 1.0 - retained_corrupt / n_corrupt
            clean_error = rng.normal(
                0.0, sigma / np.sqrt(n_dense), size=trials
            )
            if retained_corrupt:
                corrupt_error = rng.normal(
                    0.0, sigma / np.sqrt(retained_corrupt), size=trials
                )
                estimate_error = (
                    n_dense * clean_error
                    + retained_corrupt * (shift + corrupt_error)
                ) / (n_dense + retained_corrupt)
            else:
                estimate_error = clean_error
            analytic = orthogonal_bellman_risk(
                100, n_dense, n_corrupt, 0.0, beta, sigma, shift
            )["dense_mse"]
            rows.append(
                {
                    "shift_ratio": ratio,
                    "dense_corrupt_recall": beta,
                    "retained_corrupt": retained_corrupt,
                    "analytic_dense_mse": analytic,
                    "empirical_dense_mse": float(np.mean(estimate_error**2)),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    seed, trials = 71927, 20000
    rng = np.random.default_rng(seed)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    crossover = oracle_crossover_grid(rng, trials)
    rare = rare_fpr_grid(rng, trials)
    frontier = partial_deletion_frontier(rng, trials)

    non_boundary = [row for row in crossover if row["shift_ratio"] != 1.0]
    sign_accuracy = float(
        np.mean(
            [
                row["predicted_oracle_better"]
                == row["empirical_oracle_better"]
                for row in non_boundary
            ]
        )
    )
    relative_errors = []
    for row in crossover:
        if row["shift_ratio"] != 1.0:
            relative_errors.append(
                abs(
                    row["empirical_gap_no_minus_oracle"]
                    - row["analytic_gap_no_minus_oracle"]
                )
                / abs(row["analytic_gap_no_minus_oracle"])
            )
    gap_ci_coverage = float(
        np.mean(
            [
                abs(
                    row["empirical_gap_no_minus_oracle"]
                    - row["analytic_gap_no_minus_oracle"]
                )
                <= 1.96 * row["empirical_gap_se"]
                for row in crossover
            ]
        )
    )
    optima = {}
    for ratio in (0.5, 1.0, 2.0):
        cells = [row for row in frontier if row["shift_ratio"] == ratio]
        analytic_best = min(cells, key=lambda row: row["analytic_dense_mse"])
        endpoint_best = min(
            (
                row
                for row in cells
                if row["dense_corrupt_recall"] in (0.0, 1.0)
            ),
            key=lambda row: row["analytic_dense_mse"],
        )
        optima[str(ratio)] = {
            "analytic_best_recall": analytic_best["dense_corrupt_recall"],
            "analytic_best_mse": analytic_best["analytic_dense_mse"],
            "empirical_mse_at_analytic_best": analytic_best[
                "empirical_dense_mse"
            ],
            "relative_error_at_analytic_best": (
                analytic_best["empirical_dense_mse"]
                / analytic_best["analytic_dense_mse"]
                - 1.0
            ),
            "best_endpoint_recall": endpoint_best["dense_corrupt_recall"],
            "best_endpoint_mse": endpoint_best["analytic_dense_mse"],
            "relative_gain_over_best_endpoint": (
                endpoint_best["analytic_dense_mse"]
                - analytic_best["analytic_dense_mse"]
            )
            / endpoint_best["analytic_dense_mse"],
        }
    summary = {
        "seed": seed,
        "trials_per_cell": trials,
        "oracle_crossover_cells": len(crossover),
        "non_boundary_sign_accuracy": sign_accuracy,
        "analytic_gap_in_empirical_95pct_ci_fraction": gap_ci_coverage,
        "median_relative_gap_error_non_boundary": float(
            np.median(relative_errors)
        ),
        "max_relative_gap_error_non_boundary": float(np.max(relative_errors)),
        "rare_fpr_empirical_to_analytic_ratio": {
            str(row["rare_clean_fpr"]): (
                row["empirical_rare_mse"] / row["analytic_rare_mse"]
            )
            for row in rare
        },
        "partial_deletion_optima": optima,
    }

    write_csv(RESULT_DIR / "local_bridge_crossover.csv", crossover)
    write_csv(RESULT_DIR / "local_bridge_rare_fpr.csv", rare)
    write_csv(RESULT_DIR / "local_bridge_partial_frontier.csv", frontier)
    (RESULT_DIR / "local_bridge_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
