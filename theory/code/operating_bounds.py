import math

import numpy as np


def total_variation_discrete(p, q):
    """Total variation for two discrete probability vectors."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("probability vectors must have the same one-dimensional shape")
    if np.any(p < 0) or np.any(q < 0) or not np.isclose(p.sum(), 1) or not np.isclose(q.sum(), 1):
        raise ValueError("inputs must be probability vectors")
    return float(0.5 * np.abs(p - q).sum())


def joint_law(support_marginal, conditional_kernel):
    """Return P(u,z)=M(u)K^u(z) for a finite support/kernel pair."""
    marginal = np.asarray(support_marginal, dtype=np.float64)
    kernel = np.asarray(conditional_kernel, dtype=np.float64)
    if kernel.ndim != 2 or kernel.shape[0] != len(marginal):
        raise ValueError("kernel must have shape (support, evidence)")
    if np.any(kernel < 0) or not np.allclose(kernel.sum(axis=1), 1):
        raise ValueError("each conditional kernel row must sum to one")
    if np.any(marginal < 0) or not np.isclose(marginal.sum(), 1):
        raise ValueError("support marginal must sum to one")
    return marginal[:, None] * kernel


def intervention_expectation(support_marginal, conditional_kernel, intervention):
    law = joint_law(support_marginal, conditional_kernel)
    phi = np.asarray(intervention, dtype=np.float64)
    if phi.shape != law.shape or np.any((phi < 0) | (phi > 1)):
        raise ValueError("intervention must match the joint law and lie in [0,1]")
    return float(np.sum(law * phi))


def raw_metric_bridge(m0, m1, k0, k1, q, intervention):
    """Evaluate the corrected standardized bound and raw marginal-shift bridge."""
    raw_fir = intervention_expectation(m0, k0, intervention)
    raw_recall = intervention_expectation(m1, k1, intervention)
    q_fir = intervention_expectation(q, k0, intervention)
    q_recall = intervention_expectation(q, k1, intervention)
    p0q = joint_law(q, k0).ravel()
    p1q = joint_law(q, k1).ravel()
    standardized_tv = total_variation_discrete(p0q, p1q)
    marginal_penalty = total_variation_discrete(m1, q) + total_variation_discrete(m0, q)
    return {
        "raw_gap": raw_recall - raw_fir,
        "standardized_gap": q_recall - q_fir,
        "standardized_tv": standardized_tv,
        "marginal_penalty": marginal_penalty,
        "raw_gap_upper": standardized_tv + marginal_penalty,
    }


def calibration_decomposition(t_dense_armwise, t_random_armwise, t_dense_common, t_random_common):
    """Decompose a paired-arm metric change into placement and calibration drift."""
    common_placement = t_dense_common - t_random_common
    dense_drift = t_dense_armwise - t_dense_common
    random_drift = t_random_armwise - t_random_common
    return {
        "total": t_dense_armwise - t_random_armwise,
        "common_placement": common_placement,
        "dense_calibration_drift": dense_drift,
        "random_calibration_drift": random_drift,
        "reconstructed": common_placement + dense_drift - random_drift,
    }


def binary_auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if not n_pos or not n_neg:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        # Ranks are one-indexed; ties receive their average rank.
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    rank_sum_pos = ranks[labels].sum()
    return float(
        (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def paired_concordance(negative_scores, positive_scores):
    """Pairwise concordance with half credit for ties."""
    negative = np.asarray(negative_scores, dtype=np.float64)
    positive = np.asarray(positive_scores, dtype=np.float64)
    if negative.shape != positive.shape or negative.ndim != 1 or not len(negative):
        raise ValueError("paired scores must be nonempty one-dimensional arrays")
    difference = positive - negative
    return float(np.mean((difference > 0) + 0.5 * (difference == 0)))


def threshold_frontier(negative_scores, positive_scores):
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    positive_scores = np.asarray(positive_scores, dtype=np.float64)
    thresholds = np.r_[
        np.inf,
        np.unique(np.r_[negative_scores, positive_scores])[::-1],
        -np.inf,
    ]
    return [
        {
            "threshold": float(t),
            "fpr": float(np.mean(negative_scores >= t)),
            "recall": float(np.mean(positive_scores >= t)),
        }
        for t in thresholds
    ]


def empirical_j_plus(negative_scores, positive_scores):
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    positive_scores = np.asarray(positive_scores, dtype=np.float64)
    scores = np.r_[negative_scores, positive_scores]
    labels = np.r_[
        np.zeros(len(negative_scores), dtype=np.int8),
        np.ones(len(positive_scores), dtype=np.int8),
    ]
    order = np.argsort(scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    neg_below = pos_below = 0
    best = 0.0
    start = 0
    while start < len(scores):
        # Threshold at this score selects this tied group, so the relevant CDFs
        # count only observations strictly below it.
        best = max(
            best,
            neg_below / len(negative_scores) - pos_below / len(positive_scores),
        )
        end = start + 1
        while end < len(scores) and scores[end] == scores[start]:
            end += 1
        group = labels[start:end]
        pos_below += int(group.sum())
        neg_below += int(len(group) - group.sum())
        start = end
    return float(best)


def randomized_threshold_decision(scores, threshold, rho=1.0):
    """phi_{t,rho}(s)=1{s>t}+rho*1{s=t}."""
    scores = np.asarray(scores, dtype=np.float64)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [0,1]")
    return (scores > threshold).astype(float) + rho * (scores == threshold)


def max_recall_at_fpr(negative_scores, positive_scores, alpha):
    return max(
        point["recall"]
        for point in threshold_frontier(negative_scores, positive_scores)
        if point["fpr"] <= alpha + 1e-12
    )


def dkw_radius(n, delta):
    if n <= 0 or not 0.0 < delta < 1.0:
        raise ValueError("require n>0 and delta in (0,1)")
    return math.sqrt(math.log(2.0 / delta) / (2.0 * n))


def held_out_j_radius(n0, n1, delta=0.05):
    """One-sided DKW--Massart union radius for two independent cohorts."""
    return dkw_radius(n0, delta) + dkw_radius(n1, delta)


def dkw_j_interval(negative_scores, positive_scores, delta=0.05):
    j_hat = empirical_j_plus(negative_scores, positive_scores)
    radius = held_out_j_radius(len(negative_scores), len(positive_scores), delta)
    return {
        "j_hat": j_hat,
        "radius": radius,
        "lower": max(0.0, j_hat - radius),
        "upper": min(1.0, j_hat + radius),
    }


def certified_recall_upper(negative_scores, positive_scores, alpha, delta=0.05):
    interval = dkw_j_interval(negative_scores, positive_scores, delta)
    return min(1.0, alpha + interval["upper"])


def paired_finite_rule_certificate(rare_decisions, dense_decisions, delta=0.05):
    rare = np.asarray(rare_decisions, dtype=np.float64)
    dense = np.asarray(dense_decisions, dtype=np.float64)
    if rare.shape != dense.shape or rare.ndim != 2:
        raise ValueError("decision arrays must both have shape (rules, pairs)")
    if rare.shape[1] == 0 or not 0.0 < delta < 1.0:
        raise ValueError("require at least one pair and delta in (0,1)")
    if np.any((rare < 0) | (rare > 1) | (dense < 0) | (dense > 1)):
        raise ValueError("randomized decisions must lie in [0,1]")
    rules, pairs = rare.shape
    radius = math.sqrt(2.0 * math.log(2.0 * rules / delta) / pairs)
    estimates = np.mean(dense - rare, axis=1)
    return {
        "estimates": estimates,
        "radius": radius,
        "lower": np.maximum(-1.0, estimates - radius),
        "upper": np.minimum(1.0, estimates + radius),
    }


def conditional_metric_stability_bound(
    disagreement_mass, oracle_stratum_mass, plugin_stratum_mass
):
    """Bound conditional-mean drift after replacing an oracle stratum.

    The evaluated quantity may be any randomized intervention in [0, 1].
    """
    masses = (oracle_stratum_mass, plugin_stratum_mass)
    if disagreement_mass < 0 or disagreement_mass > 1:
        raise ValueError("disagreement_mass must lie in [0,1]")
    if any(m <= 0 or m > 1 for m in masses):
        raise ValueError("stratum masses must lie in (0,1]")
    return min(1.0, 2.0 * disagreement_mass / min(masses))


def support_margin_metric_bound(
    support_uniform_error,
    threshold_error,
    margin_constant,
    margin_exponent,
    oracle_stratum_mass,
    plugin_stratum_mass,
):
    """Plug-in stratum metric bound under a threshold-margin condition."""
    values = (
        support_uniform_error,
        threshold_error,
        margin_constant,
        margin_exponent,
    )
    if any(v < 0 for v in values[:-1]) or margin_exponent <= 0:
        raise ValueError("errors and margin constant must be nonnegative; exponent must be positive")
    band = support_uniform_error + threshold_error
    disagreement = min(1.0, margin_constant * band ** margin_exponent)
    return {
        "threshold_band": band,
        "disagreement_mass_upper": disagreement,
        "conditional_metric_difference_upper": conditional_metric_stability_bound(
            disagreement, oracle_stratum_mass, plugin_stratum_mass
        ),
    }


def equal_auc_counterexample(repeats=100):
    a_negative = np.ones(4 * repeats)
    a_positive = np.r_[np.full(3 * repeats, 2.0), np.zeros(repeats)]
    b_negative = np.r_[np.zeros(3 * repeats), np.full(repeats, 2.0)]
    b_positive = np.ones(4 * repeats)
    return {
        "tail_separated": (a_negative, a_positive),
        "tail_blocked": (b_negative, b_positive),
    }


def four_stratum_construction(epsilon=0.1, total_per_class=1000):
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie in (0,1)")
    rare_n = int(round(epsilon * total_per_class))
    dense_n = rare_n
    common_n = total_per_class - rare_n
    easy_n = total_per_class - dense_n
    negative = np.r_[np.zeros(common_n), np.full(rare_n, 2.0)]
    positive = np.r_[np.full(easy_n, 3.0), np.ones(dense_n)]
    return {
        "negative_scores": negative,
        "positive_scores": positive,
        "rare_clean_scores": np.full(rare_n, 2.0),
        "dense_corrupt_scores": np.ones(dense_n),
        "theoretical_auc": 1.0 - (rare_n / total_per_class) * (dense_n / total_per_class),
    }
