import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from theory.code.operating_bounds import (
    binary_auc,
    dkw_j_interval,
    equal_auc_counterexample,
    four_stratum_construction,
    max_recall_at_fpr,
    paired_finite_rule_certificate,
)
from theory.code.coverage_crossover import crossover_cell
from theory.code.coverage_bias_bridge import (
    oracle_deletion_threshold,
    orthogonal_bellman_risk,
)


def equal_auc_checks():
    result = {}
    for name, (negative, positive) in equal_auc_counterexample().items():
        scores = np.r_[negative, positive]
        labels = np.r_[
            np.zeros(len(negative), dtype=bool), np.ones(len(positive), dtype=bool)
        ]
        result[name] = {
            "auc": binary_auc(scores, labels),
            "max_recall_fpr_0p10": max_recall_at_fpr(negative, positive, 0.10),
        }
    return result


def four_stratum_checks():
    result = {}
    for epsilon in [0.20, 0.10, 0.05, 0.01]:
        data = four_stratum_construction(epsilon, total_per_class=10000)
        scores = np.r_[data["negative_scores"], data["positive_scores"]]
        labels = np.r_[
            np.zeros(len(data["negative_scores"]), dtype=bool),
            np.ones(len(data["positive_scores"]), dtype=bool),
        ]
        threshold = 1.5
        result[str(epsilon)] = {
            "empirical_auc": binary_auc(scores, labels),
            "theoretical_auc": data["theoretical_auc"],
            "rare_clean_fpr_at_1p5": float(
                np.mean(data["rare_clean_scores"] >= threshold)
            ),
            "dense_corrupt_recall_at_1p5": float(
                np.mean(data["dense_corrupt_scores"] >= threshold)
            ),
        }
    return result


def dkw_coverage(seed=2027, trials=500, n=200, delta=0.05, shift=0.5):
    rng = np.random.default_rng(seed)
    true_j = float(2.0 * norm.cdf(shift / 2.0) - 1.0)
    covered = 0
    widths = []
    for _ in range(trials):
        negative = rng.normal(0.0, 1.0, size=n)
        positive = rng.normal(shift, 1.0, size=n)
        interval = dkw_j_interval(negative, positive, delta)
        covered += interval["lower"] <= true_j <= interval["upper"]
        widths.append(interval["upper"] - interval["lower"])
    return {
        "seed": seed,
        "trials": trials,
        "n_per_class": n,
        "nominal_coverage": 1.0 - delta,
        "observed_coverage": covered / trials,
        "true_j_plus": true_j,
        "mean_interval_width": float(np.mean(widths)),
    }


def paired_rule_coverage(seed=4047, trials=500, pairs=500, delta=0.05):
    rng = np.random.default_rng(seed)
    rare_prob = np.asarray([0.10, 0.20, 0.30])
    dense_prob = np.asarray([0.40, 0.40, 0.35])
    truth = dense_prob - rare_prob
    covered = 0
    radius = None
    for _ in range(trials):
        rare = rng.random((len(truth), pairs)) < rare_prob[:, None]
        dense = rng.random((len(truth), pairs)) < dense_prob[:, None]
        certificate = paired_finite_rule_certificate(rare, dense, delta)
        radius = certificate["radius"]
        covered += bool(
            np.all(certificate["lower"] <= truth)
            and np.all(truth <= certificate["upper"])
        )
    return {
        "seed": seed,
        "trials": trials,
        "pairs": pairs,
        "rules": len(truth),
        "nominal_simultaneous_coverage": 1.0 - delta,
        "observed_simultaneous_coverage": covered / trials,
        "radius": radius,
        "true_advantages": truth.tolist(),
    }


def coverage_bias_bridge_check(seed=6119, trials=50000):
    rng = np.random.default_rng(seed)
    n_rare, n_dense, n_corrupt = 100, 200, 40
    alpha, beta, sigma = 0.20, 0.50, 1.0
    m_rare = int((1.0 - alpha) * n_rare)
    m_corrupt = int((1.0 - beta) * n_corrupt)
    m_dense = n_dense + m_corrupt
    threshold = oracle_deletion_threshold(n_dense, n_corrupt, sigma)
    result = {
        "seed": seed,
        "trials": trials,
        "counts": {
            "rare_clean": n_rare,
            "dense_clean": n_dense,
            "dense_corrupt": n_corrupt,
        },
        "oracle_shift_threshold": threshold,
        "shift_cases": {},
    }
    for shift in (0.10, 0.50):
        analytic = orthogonal_bellman_risk(
            n_rare, n_dense, n_corrupt, alpha, beta, sigma, shift
        )
        rare_error = rng.normal(0.0, sigma / np.sqrt(m_rare), size=trials)
        dense_error = (
            shift * m_corrupt / m_dense
            + rng.normal(0.0, sigma / np.sqrt(m_dense), size=trials)
        )
        empirical_total_mse = float(np.mean(rare_error**2 + dense_error**2))
        no_delete = orthogonal_bellman_risk(
            n_rare, n_dense, n_corrupt, alpha, 0.0, sigma, shift
        )
        oracle = orthogonal_bellman_risk(
            n_rare, n_dense, n_corrupt, alpha, 1.0, sigma, shift
        )
        result["shift_cases"][str(shift)] = {
            "analytic_total_mse": analytic["total_parameter_mse"],
            "empirical_total_mse": empirical_total_mse,
            "relative_monte_carlo_error": (
                empirical_total_mse / analytic["total_parameter_mse"] - 1.0
            ),
            "no_deletion_dense_mse": no_delete["dense_mse"],
            "oracle_deletion_dense_mse": oracle["dense_mse"],
            "oracle_better": oracle["dense_mse"] < no_delete["dense_mse"],
        }
    return result


def main():
    crossover = {
        str(bias_gap): crossover_cell(
            delta=1.0, pi_rare=0.02, pi_dense=0.22,
            bias_gap=bias_gap, sigma=0.6,
        )
        for bias_gap in (0.45, 0.30, 0.20, 0.10, 0.00)
    }
    payload = {
        "equal_auc": equal_auc_checks(),
        "four_stratum": four_stratum_checks(),
        "dkw_coverage_by_n": {
            str(n): dkw_coverage(seed=2027 + n, n=n)
            for n in (200, 1000, 5000)
        },
        "coverage_crossover": crossover,
        "paired_finite_rule_coverage": paired_rule_coverage(),
        "coverage_bias_bridge": coverage_bias_bridge_check(),
    }
    out = Path("theory/results/theory_checks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
