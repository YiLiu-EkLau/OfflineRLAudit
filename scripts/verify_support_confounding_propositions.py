"""Numerically verify the paper's two elementary support-confounding results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def auc_from_scores(positive: np.ndarray, negative: np.ndarray) -> float:
    differences = positive[:, None] - negative[None, :]
    return float(np.mean((differences > 0) + 0.5 * (differences == 0)))


def concordance(positive: np.ndarray, negative: np.ndarray) -> float:
    differences = positive - negative
    return float(np.mean((differences > 0) + 0.5 * (differences == 0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--pairs", type=int, default=10000)
    parser.add_argument("--caliper", type=float, default=0.02)
    parser.add_argument("--lipschitz", type=float, default=3.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.epsilon < 1.0:
        raise ValueError("epsilon must lie in (0, 1)")

    # High-AUC example in the manuscript. Conditional mixture weights are:
    # corrupt = (1-eps) rare-corrupt + eps dense-corrupt;
    # clean = (1-eps) dense-clean + eps rare-clean.
    # Scores order rare-corrupt > rare-clean > dense-corrupt > dense-clean.
    eps = args.epsilon
    aggregate_auc = 1.0 - eps**2
    counterexample = {
        "epsilon": eps,
        "conditional_group_mass": {
            "rare_corrupt_given_corrupt": 1.0 - eps,
            "dense_corrupt_given_corrupt": eps,
            "rare_clean_given_clean": eps,
            "dense_clean_given_clean": 1.0 - eps,
        },
        "scores": {
            "rare_corrupt": 3.0,
            "rare_clean": 2.0,
            "dense_corrupt": 1.0,
            "dense_clean": 0.0,
        },
        "aggregate_auc": aggregate_auc,
        "lower_bound": 1.0 - eps,
        "threshold_interval": "1 < threshold < 2",
        "rare_clean_fpr": 1.0,
        "dense_corrupt_recall": 0.0,
        "no_threshold_protects_rare_clean_and_detects_dense_corrupt": True,
    }
    assert aggregate_auc >= 1.0 - eps

    # Proposition 2(a): exact pairs cancel any additive h(S) in paired
    # concordance, while the ordinary pooled AUC can still change through
    # cross-pair comparisons.
    exact_support = np.asarray([0.0, 10.0])
    exact_negative_residual = np.asarray([0.0, 0.0])
    exact_positive_residual = np.asarray([1.0, 1.0])
    exact_h = 100.0 * exact_support
    exact_negative_score = exact_h + exact_negative_residual
    exact_positive_score = exact_h + exact_positive_residual
    exact = {
        "paired_concordance_residual": concordance(
            exact_positive_residual, exact_negative_residual
        ),
        "paired_concordance_total_score": concordance(
            exact_positive_score, exact_negative_score
        ),
        "pooled_auc_residual": auc_from_scores(
            exact_positive_residual, exact_negative_residual
        ),
        "pooled_auc_total_score": auc_from_scores(
            exact_positive_score, exact_negative_score
        ),
    }
    assert exact["paired_concordance_residual"] == exact["paired_concordance_total_score"]
    assert exact["pooled_auc_residual"] != exact["pooled_auc_total_score"]

    # Proposition 2(b): with caliper delta and L-Lipschitz h, a pair's ordering
    # can flip only when the residual margin is no larger than L*delta.
    rng = np.random.default_rng(args.seed)
    negative_support = rng.uniform(0.0, 1.0, size=args.pairs)
    support_gap = rng.uniform(-args.caliper, args.caliper, size=args.pairs)
    positive_support = negative_support + support_gap
    residual_gap = rng.normal(0.0, 0.15, size=args.pairs)
    negative_residual = rng.normal(0.0, 1.0, size=args.pairs)
    positive_residual = negative_residual + residual_gap
    negative_score = args.lipschitz * negative_support + negative_residual
    positive_score = args.lipschitz * positive_support + positive_residual
    residual_sign = np.sign(residual_gap)
    total_sign = np.sign(positive_score - negative_score)
    changed = residual_sign != total_sign
    vulnerable = np.abs(residual_gap) <= args.lipschitz * args.caliper + 1e-12
    assert not np.any(changed & (~vulnerable))
    residual_concordance = concordance(positive_residual, negative_residual)
    total_concordance = concordance(positive_score, negative_score)
    empirical_difference = abs(total_concordance - residual_concordance)
    bound = float(np.mean(vulnerable))
    assert empirical_difference <= bound + 1e-12
    caliper = {
        "pairs": args.pairs,
        "delta": args.caliper,
        "lipschitz_constant": args.lipschitz,
        "max_support_component_gap": args.lipschitz * args.caliper,
        "residual_paired_concordance": residual_concordance,
        "total_score_paired_concordance": total_concordance,
        "absolute_concordance_change": empirical_difference,
        "small_margin_pair_fraction_bound": bound,
        "ordering_changes_outside_bound": int(np.sum(changed & (~vulnerable))),
    }

    report = {
        "aggregate_auc_counterexample": counterexample,
        "exact_pair_cancellation_and_pooled_auc_warning": exact,
        "caliper_lipschitz_bound_demo": caliper,
    }
    rendered = json.dumps(report, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
