import numpy as np
import pytest

from theory.code.operating_bounds import (
    binary_auc,
    calibration_decomposition,
    dkw_j_interval,
    empirical_j_plus,
    equal_auc_counterexample,
    four_stratum_construction,
    held_out_j_radius,
    intervention_expectation,
    max_recall_at_fpr,
    paired_concordance,
    paired_finite_rule_certificate,
    randomized_threshold_decision,
    raw_metric_bridge,
    total_variation_discrete,
    conditional_metric_stability_bound,
    support_margin_metric_bound,
)
from theory.code.coverage_crossover import crossover_cell
from theory.code.coverage_bias_bridge import (
    oracle_deletion_is_better,
    oracle_deletion_threshold,
    orthogonal_bellman_risk,
    rare_direction_confidence_lower_bound,
    remaining_corruption_bias_upper_bound,
)


def test_equal_auc_counterexample():
    examples = equal_auc_counterexample()
    a_negative, a_positive = examples["tail_separated"]
    b_negative, b_positive = examples["tail_blocked"]
    a_auc = binary_auc(
        np.r_[a_negative, a_positive],
        np.r_[np.zeros(len(a_negative), bool), np.ones(len(a_positive), bool)],
    )
    b_auc = binary_auc(
        np.r_[b_negative, b_positive],
        np.r_[np.zeros(len(b_negative), bool), np.ones(len(b_positive), bool)],
    )
    assert a_auc == b_auc == 0.75
    assert max_recall_at_fpr(a_negative, a_positive, 0.10) == 0.75
    assert max_recall_at_fpr(b_negative, b_positive, 0.10) == 0.0


def test_exact_pair_support_cancellation_including_ties():
    support = np.asarray([0.1, 0.4, 0.9])
    g_negative = np.asarray([0.0, 1.0, 2.0])
    g_positive = np.asarray([1.0, 1.0, 0.0])
    support_component = 3.0 * support - 0.2
    score_negative = support_component + g_negative
    score_positive = support_component + g_positive
    assert paired_concordance(g_negative, g_positive) == 0.5
    assert paired_concordance(score_negative, score_positive) == 0.5


def test_old_unmatched_tv_statement_counterexample_and_corrected_q_bound():
    # U in {0,1}; Z is constant and the conditional evidence kernels coincide.
    m0 = np.asarray([0.1, 0.9])
    m1 = np.asarray([0.9, 0.1])
    q = np.asarray([0.5, 0.5])
    kernel = np.ones((2, 1))
    phi = np.asarray([[1.0], [0.0]])
    raw_gap = (
        intervention_expectation(m1, kernel, phi)
        - intervention_expectation(m0, kernel, phi)
    )
    result = raw_metric_bridge(m0, m1, kernel, kernel, q, phi)
    assert np.isclose(raw_gap, 0.8)
    assert result["standardized_tv"] == 0.0
    assert result["standardized_gap"] == 0.0
    assert result["standardized_gap"] <= result["standardized_tv"]


def test_raw_metric_bridge_with_distinct_conditional_kernels():
    m0 = np.asarray([0.7, 0.3])
    m1 = np.asarray([0.2, 0.8])
    q = np.asarray([0.5, 0.5])
    k0 = np.asarray([[0.8, 0.2], [0.6, 0.4]])
    k1 = np.asarray([[0.5, 0.5], [0.1, 0.9]])
    phi = np.asarray([[0.0, 1.0], [0.0, 1.0]])
    result = raw_metric_bridge(m0, m1, k0, k1, q, phi)
    assert result["standardized_gap"] <= result["standardized_tv"] + 1e-12
    assert result["raw_gap"] <= result["raw_gap_upper"] + 1e-12
    assert np.isclose(total_variation_discrete(m0, q), 0.2)


def test_calibration_decomposition_identity():
    result = calibration_decomposition(0.41, 0.30, 0.35, 0.32)
    assert np.isclose(result["total"], 0.11)
    assert np.isclose(result["total"], result["reconstructed"])


def test_four_stratum_identity_and_reversal():
    for epsilon in (0.2, 0.1, 0.05):
        data = four_stratum_construction(epsilon, total_per_class=10000)
        score = np.r_[data["negative_scores"], data["positive_scores"]]
        label = np.r_[
            np.zeros(len(data["negative_scores"]), bool),
            np.ones(len(data["positive_scores"]), bool),
        ]
        assert abs(binary_auc(score, label) - (1.0 - epsilon**2)) < 1e-12
        assert np.mean(data["rare_clean_scores"] >= 1.5) == 1.0
        assert np.mean(data["dense_corrupt_scores"] >= 1.5) == 0.0


def test_dkw_interval_contains_empirical_j():
    rng = np.random.default_rng(0)
    interval = dkw_j_interval(
        rng.normal(size=100), rng.normal(0.5, 1.0, size=120), delta=0.05
    )
    assert interval["lower"] <= interval["j_hat"] <= interval["upper"]
    assert 0.0 <= interval["lower"] <= interval["upper"] <= 1.0


def test_empirical_j_plus_canonical_score_cases():
    identical = np.asarray([0.0, 1.0, 2.0, 2.0])
    assert empirical_j_plus(identical, identical) == 0.0
    assert empirical_j_plus(np.zeros(4), np.ones(4)) == 1.0
    assert empirical_j_plus(np.ones(4), np.zeros(4)) == 0.0


def test_randomized_threshold_ties_are_convex_combinations():
    scores = np.asarray([0.0, 1.0, 1.0, 2.0])
    low = randomized_threshold_decision(scores, 1.0, rho=0.0)
    high = randomized_threshold_decision(scores, 1.0, rho=1.0)
    middle = randomized_threshold_decision(scores, 1.0, rho=0.25)
    assert np.allclose(middle, 0.75 * low + 0.25 * high)


def test_held_out_certificate_radius_is_monotone():
    assert held_out_j_radius(200, 300, 0.05) < held_out_j_radius(100, 150, 0.05)
    assert held_out_j_radius(100, 150, 0.01) > held_out_j_radius(100, 150, 0.05)


def test_coverage_crossover_matches_boundary():
    for bias_gap in (0.4, 0.21, 0.2, 0.19, 0.0):
        result = crossover_cell(
            delta=1.0, pi_rare=0.02, pi_dense=0.22,
            bias_gap=bias_gap, sigma=0.6,
        )
        assert (
            result["conditioned_better"]
            == result["theorem_predicts_conditioned_better"]
        )


def test_paired_finite_rule_certificate_shapes_and_truth():
    rng = np.random.default_rng(3)
    rare = rng.random((3, 1000)) < np.asarray([0.1, 0.2, 0.3])[:, None]
    dense = rng.random((3, 1000)) < np.asarray([0.4, 0.4, 0.35])[:, None]
    result = paired_finite_rule_certificate(rare, dense, delta=0.05)
    truth = np.asarray([0.3, 0.2, 0.05])
    assert result["estimates"].shape == (3,)
    assert np.all(result["lower"] <= truth)
    assert np.all(truth <= result["upper"])


def test_orthogonal_bellman_risk_terms_and_rare_fpr_monotonicity():
    base = orthogonal_bellman_risk(100, 200, 40, 0.0, 0.5, 1.0, 0.5)
    harmed = orthogonal_bellman_risk(100, 200, 40, 0.5, 0.5, 1.0, 0.5)
    assert base["retained_rare_clean"] == 100
    assert base["retained_dense_corrupt"] == 20
    assert np.isclose(base["dense_bias"], 0.5 * 20 / 220)
    assert np.isclose(harmed["rare_variance"], 2.0 * base["rare_variance"])
    assert np.isclose(
        harmed["total_parameter_mse"] - base["total_parameter_mse"],
        harmed["rare_variance"] - base["rare_variance"],
    )


def test_oracle_deletion_crossover_has_correct_direction():
    threshold = oracle_deletion_threshold(200, 40, 1.0)
    assert np.isclose(threshold["shift_squared_threshold"], 0.03)
    assert not oracle_deletion_is_better(200, 40, 1.0, 0.1)
    assert oracle_deletion_is_better(200, 40, 1.0, 0.5)
    for shift, expected in ((0.1, False), (0.5, True)):
        keep = orthogonal_bellman_risk(100, 200, 40, 0.0, 0.0, 1.0, shift)
        oracle = orthogonal_bellman_risk(100, 200, 40, 0.0, 1.0, 1.0, shift)
        assert (oracle["dense_mse"] < keep["dense_mse"]) == expected


def test_weighted_interface_bounds_are_tight_in_aligned_scalar_case():
    confidence = rare_direction_confidence_lower_bound(100, 0.75, 2.0, 1.0)
    assert np.isclose(confidence, 1.0 / np.sqrt(301.0))
    bias = remaining_corruption_bias_upper_bound(40, 0.25, 2.0, 0.5, 4.0)
    assert np.isclose(bias["target_bias_norm_upper"], 10.0)
    assert np.isclose(bias["parameter_bias_norm_upper"], 2.5)


def test_conditional_metric_stability_bound_covers_event_replacement():
    # On a four-atom population, A and B disagree on mass 0.1.  The chosen
    # intervention maximizes their conditional-mean separation in this example.
    probability = np.asarray([0.4, 0.1, 0.1, 0.4])
    event_a = np.asarray([1, 1, 0, 0], dtype=bool)
    event_b = np.asarray([1, 0, 1, 0], dtype=bool)
    intervention = np.asarray([0.0, 1.0, 0.0, 0.0])
    disagreement = float(probability[event_a ^ event_b].sum())
    mass_a = float(probability[event_a].sum())
    mass_b = float(probability[event_b].sum())
    mean_a = float((probability * event_a * intervention).sum() / mass_a)
    mean_b = float((probability * event_b * intervention).sum() / mass_b)
    bound = conditional_metric_stability_bound(disagreement, mass_a, mass_b)
    assert abs(mean_a - mean_b) <= bound


def test_support_margin_bound_combines_score_and_threshold_error():
    result = support_margin_metric_bound(
        support_uniform_error=0.02,
        threshold_error=0.01,
        margin_constant=2.0,
        margin_exponent=1.0,
        oracle_stratum_mass=0.2,
        plugin_stratum_mass=0.18,
    )
    assert np.isclose(result["threshold_band"], 0.03)
    assert np.isclose(result["disagreement_mass_upper"], 0.06)
    assert np.isclose(result["conditional_metric_difference_upper"], 2.0 / 3.0)


def test_support_margin_bound_requires_positive_margin_exponent():
    with pytest.raises(ValueError):
        support_margin_metric_bound(0.0, 0.0, 1.0, 0.0, 0.2, 0.2)
