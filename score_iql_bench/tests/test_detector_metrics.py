import numpy as np

from score_iql_bench.detectors import (
    _binary_auc,
    _fpr_at_recall,
    _recall_at_fpr,
    apply_conditional_rank_calibrator,
    fit_conditional_rank_calibrator,
    matching_balance_report,
    operating_audit,
    randomized_fixed_fir,
    randomized_top_budget,
)


def test_binary_auc_uses_half_credit_for_ties():
    scores = np.asarray([0.0, 1.0, 1.0, 2.0])
    labels = np.asarray([False, False, True, True])
    assert _binary_auc(scores, labels) == 0.875


def test_fixed_fpr_frontier_never_exceeds_budget_due_to_ties():
    scores = np.asarray([1.0, 1.0, 0.0, 0.0, 1.0, 2.0])
    negatives = np.asarray([True, True, True, True, False, False])
    positives = ~negatives
    # Selecting the tied score-1 negative group would have FPR=.5, so the
    # admissible upper-tail threshold sits just above 1 and recalls only score 2.
    assert _recall_at_fpr(scores, positives, negatives, 0.25) == 0.5


def test_fpr_at_recall_includes_the_positive_boundary_tie():
    scores = np.asarray([2.0, 1.0, 2.0, 2.0, 1.0, 1.0])
    negatives = np.asarray([True, True, False, False, False, False])
    positives = ~negatives
    assert _fpr_at_recall(scores, positives, negatives, 0.5) == 0.5


def test_randomized_budget_is_exact_and_tie_neutral():
    scores = np.asarray([2.0, 1.0, 1.0, 1.0, 0.0])
    phi = randomized_top_budget(scores, 0.4)
    assert np.isclose(phi.sum(), 2.0)
    assert phi[0] == 1.0
    assert np.allclose(phi[1:4], 1.0 / 3.0)


def test_randomized_fixed_fir_interpolates_boundary_tie():
    scores = np.asarray([2.0, 1.0, 1.0, 1.0])
    negatives = np.asarray([False, True, True, False])
    positives = ~negatives
    fir, recall = randomized_fixed_fir(scores, positives, negatives, 0.25)
    assert np.isclose(fir, 0.25)
    assert np.isclose(recall, 0.625)


def test_operating_audit_reports_weighted_errors():
    scores = np.asarray([3.0, 2.0, 1.0, 0.0])
    rare_clean = np.asarray([False, True, False, True])
    dense_corrupt = ~rare_clean
    audit = operating_audit(scores, rare_clean, dense_corrupt, budgets=(0.5,))
    point = audit["budget_frontier"]["0.50"]
    assert point["rare_clean_fir"] == 0.5
    assert point["dense_corrupt_recall"] == 0.5
    assert point["critical_error_lambda"]["0.50"] == 0.5


def test_matching_balance_reports_retention_and_support_balance():
    support = np.asarray([0.10, 0.20, 0.11, 0.21])
    rare = np.asarray([True, True, False, False])
    dense = ~rare
    report = matching_balance_report(
        support, rare, dense, caliper=0.02,
        covariates={"state": np.asarray([[0.0], [1.0], [0.1], [1.1]])},
    )
    assert report["matched_pair_n"] == 2
    assert np.isclose(report["rare_clean_retained_fraction"], 1.0)
    assert report["support_after"]["ks"] <= 0.5


def test_fixed_conditional_calibrator_uses_reference_distribution():
    reference_residual = np.asarray([0.0, 1.0, 10.0, 11.0])
    reference_support = np.asarray([0.0, 0.1, 0.9, 1.0])
    calibrator = fit_conditional_rank_calibrator(
        reference_residual, reference_support, bins=2
    )
    score = apply_conditional_rank_calibrator(
        np.asarray([0.5, 12.0]), np.asarray([0.05, 0.95]), calibrator
    )
    assert np.allclose(score, np.asarray([1.0 / 3.0, 2.0 / 3.0]))
