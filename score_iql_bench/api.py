"""Validated, NumPy-only entry points for auditing row-aligned scores.

Larger scores mean greater intervention priority. All masks are boolean vectors
aligned with the scores.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import _metrics
from ._metrics import knn_support_score

__all__ = [
    "detector_report", "operating_audit", "matching_balance_report",
    "randomized_top_budget", "randomized_fixed_fir", "randomized_fixed_recall",
    "knn_support_score",
]

DEFAULT_BUDGETS = (0.01, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
DEFAULT_FIR_TARGETS = (0.05, 0.10, 0.20, 0.25)
DEFAULT_RECALL_TARGETS = (0.25, 0.50, 0.75)


def _vector(value, name, n=None):
    value = np.asarray(value)
    if value.ndim != 1 or value.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if n is not None and len(value) != n:
        raise ValueError(f"{name} must have shape ({n},), got {value.shape}")
    if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return value


def _mask(value, name, n):
    value = np.asarray(value)
    if value.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {value.shape}")
    if value.dtype.kind != "b":
        raise ValueError(f"{name} must have boolean dtype (True/False)")
    return value


def _probability(value, name):
    scalar = np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    value = float(scalar)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return value


def _targets(values, name):
    try:
        checked = tuple(_probability(value, name) for value in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of numbers in [0, 1]") from exc
    keys = [f"{value:.2f}" for value in checked]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{name} must have distinct keys at two decimal places")
    return checked


def _groups(score, first, second, first_name, second_name):
    score = _vector(score, "score")
    first = _mask(first, first_name, len(score))
    second = _mask(second, second_name, len(score))
    for name, mask in ((first_name, first), (second_name, second)):
        if not mask.any():
            raise ValueError(f"{name} must contain at least one row")
    if np.any(first & second):
        raise ValueError(f"{first_name} and {second_name} must be disjoint")
    return score, first, second


def _caliper(value):
    scalar = np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "iuf":
        raise ValueError("caliper must be a finite nonnegative number")
    value = float(scalar)
    if not np.isfinite(value) or value < 0:
        raise ValueError("caliper must be a finite nonnegative number")
    return value


def randomized_top_budget(score, budget):
    """Return per-row selection probabilities whose mean is exactly budget."""
    return _metrics.randomized_top_budget(
        _vector(score, "score"), _probability(budget, "budget")
    )


def randomized_fixed_fir(score, positives, negatives, target_fir):
    """Return (FIR, recall), maximizing upper-tail recall at exact FIR."""
    score, positives, negatives = _groups(
        score, positives, negatives, "positives", "negatives"
    )
    return _metrics.randomized_fixed_fir(
        score, positives, negatives, _probability(target_fir, "target_fir")
    )


def randomized_fixed_recall(score, positives, negatives, target_recall):
    """Return (recall, FIR), minimizing upper-tail FIR at exact recall.

    Stop at the first score boundary that achieves the target. In particular,
    target zero selects no rows; negatives below a reached target are excluded.
    """
    score, positives, negatives = _groups(
        score, positives, negatives, "positives", "negatives"
    )
    return _metrics.randomized_fixed_recall(
        score, positives, negatives, _probability(target_recall, "target_recall")
    )


def operating_audit(
    score, rare_clean, dense_corrupt, budgets=DEFAULT_BUDGETS, *,
    fir_targets=DEFAULT_FIR_TARGETS, recall_targets=DEFAULT_RECALL_TARGETS,
):
    """Report budget, fixed rare-clean FIR, and fixed dense-corrupt recall.

    REC is ``rare_clean``; DEC is ``dense_corrupt``. Both groups must be
    nonempty and disjoint. Other rows count toward the global budget. Boundary
    ties share a selection probability; no random number generator is used.
    Target sequences may be empty to skip that family of operating points.
    """
    score, rare_clean, dense_corrupt = _groups(
        score, rare_clean, dense_corrupt, "rare_clean", "dense_corrupt"
    )
    budgets = _targets(budgets, "budgets")
    fir_targets = _targets(fir_targets, "fir_targets")
    recall_targets = _targets(recall_targets, "recall_targets")
    return _metrics.operating_audit(
        score, rare_clean, dense_corrupt, budgets,
        fir_targets=fir_targets, recall_targets=recall_targets,
    )


def detector_report(
    scores, is_rare, is_corrupt, is_dense, support_score=None,
    support_match_mode="range", support_match_caliper=0.02,
    include_operating_audit=True, *, budgets=DEFAULT_BUDGETS,
    fir_targets=DEFAULT_FIR_TARGETS, recall_targets=DEFAULT_RECALL_TARGETS,
):
    """Compare named scores with fixed row-aligned support and corruption masks.

    Requires at least one rare-clean, dense-corrupt, and common-clean row.
    Use ``operating_audit`` when only the first two groups are available.
    The additional quantile-threshold metrics keep the experiment convention;
    read ``operating_audit`` for exact expected budgets and targets.
    """
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a nonempty mapping of names to score vectors")
    checked = {}
    n = None
    for name, score in scores.items():
        if not isinstance(name, str) or not name:
            raise ValueError("each score name must be a nonempty string")
        checked[name] = _vector(score, f"scores[{name!r}]", n)
        n = len(checked[name])
    is_rare = _mask(is_rare, "is_rare", n)
    is_corrupt = _mask(is_corrupt, "is_corrupt", n)
    is_dense = _mask(is_dense, "is_dense", n)
    rare_clean, dense_corrupt = is_rare & ~is_corrupt, is_dense & is_corrupt
    for name, group in (("rare_clean", rare_clean), ("dense_corrupt", dense_corrupt),
                        ("common_clean", ~is_rare & ~is_corrupt)):
        if not group.any():
            raise ValueError(f"{name} must contain at least one row")
    if support_match_mode not in ("range", "caliper"):
        raise ValueError("support_match_mode must be 'range' or 'caliper'")
    support_match_caliper = _caliper(support_match_caliper)
    if support_score is not None:
        support_score = _vector(support_score, "support_score", n)
    if not isinstance(include_operating_audit, (bool, np.bool_)):
        raise ValueError("include_operating_audit must be boolean")
    budgets = _targets(budgets, "budgets")
    fir_targets = _targets(fir_targets, "fir_targets")
    recall_targets = _targets(recall_targets, "recall_targets")
    report = _metrics.detector_report(
        checked, is_rare, is_corrupt, is_dense, support_score,
        support_match_mode, support_match_caliper, include_operating_audit=False,
    )
    if include_operating_audit:
        for name, score in checked.items():
            report[name]["operating_audit"] = operating_audit(
                score, rare_clean, dense_corrupt, budgets,
                fir_targets=fir_targets, recall_targets=recall_targets,
            )
    return report


def matching_balance_report(support, rare_clean, dense_corrupt, caliper, covariates=None):
    """Report retention and balance for fixed, no-replacement caliper pairs."""
    support, rare_clean, dense_corrupt = _groups(
        support, rare_clean, dense_corrupt, "rare_clean", "dense_corrupt"
    )
    if covariates is not None and not isinstance(covariates, Mapping):
        raise ValueError("covariates must be a mapping of names to row-aligned arrays")
    checked = {}
    for name, values in (covariates or {}).items():
        values = np.asarray(values)
        if (values.ndim not in (1, 2) or len(values) != len(support)
                or (values.ndim == 2 and values.shape[1] == 0)):
            raise ValueError(f"covariates[{name!r}] must have shape (N,) or (N, D) with D > 0")
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"covariates[{name!r}] must contain finite real numbers")
        checked[name] = values
    return _metrics.matching_balance_report(
        support, rare_clean, dense_corrupt, _caliper(caliper), checked
    )
