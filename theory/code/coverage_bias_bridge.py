"""Exact coverage--bias calculations for a stylized Bellman regression.

The model uses one-step linear fitted-Q regression.
"""

from __future__ import annotations

import math


def orthogonal_bellman_risk(
    n_rare_clean: float,
    n_dense_clean: float,
    n_dense_corrupt: float,
    rare_clean_fpr: float,
    dense_corrupt_recall: float,
    sigma: float,
    corruption_shift: float,
) -> dict[str, float]:
    """Return the exact two-coordinate OLS MSE in Theorem 6."""

    if any(x <= 0 for x in (n_rare_clean, n_dense_clean, n_dense_corrupt)):
        raise ValueError("all stratum counts must be positive")
    if not 0.0 <= rare_clean_fpr < 1.0:
        raise ValueError("rare_clean_fpr must lie in [0,1)")
    if not 0.0 <= dense_corrupt_recall <= 1.0:
        raise ValueError("dense_corrupt_recall must lie in [0,1]")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")

    retained_rare = (1.0 - rare_clean_fpr) * n_rare_clean
    retained_corrupt = (1.0 - dense_corrupt_recall) * n_dense_corrupt
    retained_dense = n_dense_clean + retained_corrupt
    rare_variance = sigma**2 / retained_rare
    dense_variance = sigma**2 / retained_dense
    dense_bias = corruption_shift * retained_corrupt / retained_dense
    dense_mse = dense_variance + dense_bias**2
    return {
        "retained_rare_clean": retained_rare,
        "retained_dense_corrupt": retained_corrupt,
        "retained_dense_total": retained_dense,
        "rare_variance": rare_variance,
        "dense_variance": dense_variance,
        "dense_bias": dense_bias,
        "dense_bias_squared": dense_bias**2,
        "dense_mse": dense_mse,
        "total_parameter_mse": rare_variance + dense_mse,
    }


def oracle_deletion_threshold(
    n_dense_clean: float, n_dense_corrupt: float, sigma: float
) -> dict[str, float]:
    """Threshold from Corollary 3 for oracle deletion versus no deletion."""

    if n_dense_clean <= 0 or n_dense_corrupt <= 0:
        raise ValueError("dense counts must be positive")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    threshold_squared = (
        sigma**2
        * (n_dense_clean + n_dense_corrupt)
        / (n_dense_clean * n_dense_corrupt)
    )
    return {
        "shift_squared_threshold": threshold_squared,
        "absolute_shift_threshold": math.sqrt(threshold_squared),
    }


def oracle_deletion_is_better(
    n_dense_clean: float,
    n_dense_corrupt: float,
    sigma: float,
    corruption_shift: float,
) -> bool:
    threshold = oracle_deletion_threshold(n_dense_clean, n_dense_corrupt, sigma)
    return corruption_shift**2 > threshold["shift_squared_threshold"]


def rare_direction_confidence_lower_bound(
    n_rare_clean: float,
    retained_weight_fraction: float,
    feature_projection_cap: float,
    ridge: float,
) -> float:
    """Lemma 1 lower bound on sqrt(v^T G^{-1} v)."""

    if n_rare_clean <= 0 or not 0.0 <= retained_weight_fraction <= 1.0:
        raise ValueError("invalid count or retained fraction")
    if feature_projection_cap < 0 or ridge <= 0:
        raise ValueError("feature cap must be nonnegative and ridge positive")
    information_upper = (
        ridge
        + n_rare_clean * retained_weight_fraction * feature_projection_cap**2
    )
    return 1.0 / math.sqrt(information_upper)


def remaining_corruption_bias_upper_bound(
    n_dense_corrupt: float,
    retained_weight_fraction: float,
    feature_norm_cap: float,
    corruption_cap: float,
    ridge: float,
) -> dict[str, float]:
    """Lemma 1 bounds on target bias and ridge parameter displacement."""

    if n_dense_corrupt < 0 or not 0.0 <= retained_weight_fraction <= 1.0:
        raise ValueError("invalid count or retained fraction")
    if feature_norm_cap < 0 or corruption_cap < 0 or ridge <= 0:
        raise ValueError("caps must be nonnegative and ridge positive")
    target_bias = (
        n_dense_corrupt
        * retained_weight_fraction
        * feature_norm_cap
        * corruption_cap
    )
    return {
        "target_bias_norm_upper": target_bias,
        "parameter_bias_norm_upper": target_bias / ridge,
    }

