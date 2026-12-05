"""NumPy metric implementations shared with the original experiment entry points."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=bool)
    pos = int(labels.sum())
    neg = int((~labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    midranks = 0.5 * ((starts + 1) + ends)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.repeat(midranks, ends - starts)
    rank_sum_pos = ranks[labels].sum()
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def _recall_at_fpr(scores: np.ndarray, positives: np.ndarray, negatives: np.ndarray, max_fpr: float) -> float:
    if positives.sum() == 0 or negatives.sum() == 0:
        return float("nan")
    neg_scores = np.asarray(scores[negatives])
    values, counts = np.unique(neg_scores, return_counts=True)
    values, counts = values[::-1], counts[::-1]
    cumulative = np.cumsum(counts) / len(neg_scores)
    allowed = np.flatnonzero(cumulative <= max_fpr + 1e-12)
    threshold = (
        values[allowed[-1]]
        if len(allowed)
        else np.nextafter(values[0], np.inf)
    )
    return float((scores[positives] >= threshold).mean())


def _fpr_at_recall(scores: np.ndarray, positives: np.ndarray, negatives: np.ndarray, min_recall: float) -> float:
    if positives.sum() == 0 or negatives.sum() == 0:
        return float("nan")
    pos_scores = np.asarray(scores[positives])
    values, counts = np.unique(pos_scores, return_counts=True)
    values, counts = values[::-1], counts[::-1]
    cumulative = np.cumsum(counts) / len(pos_scores)
    reaching = np.flatnonzero(cumulative + 1e-12 >= min_recall)
    threshold = values[reaching[0]]
    return float((scores[negatives] >= threshold).mean())


def _hist_overlap(a: np.ndarray, b: np.ndarray, bins: int = 30) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi <= lo:
        return 1.0
    ha, edges = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    width = edges[1] - edges[0]
    return float(np.minimum(ha, hb).sum() * width)


def _overlap_range(a: np.ndarray, b: np.ndarray, q_low: float = 0.1, q_high: float = 0.9) -> tuple:
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    lo = max(float(np.quantile(a, q_low)), float(np.quantile(b, q_low)))
    hi = min(float(np.quantile(a, q_high)), float(np.quantile(b, q_high)))
    if hi <= lo:
        lo = max(float(a.min()), float(b.min()))
        hi = min(float(a.max()), float(b.max()))
    return lo, hi


def _caliper_matched_pairs(
    support: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    caliper: float,
) -> tuple:
    """Greedily form no-replacement pairs with nearby support scores."""
    a_idx = np.flatnonzero(group_a)
    b_idx = np.flatnonzero(group_b)
    a_idx = a_idx[np.argsort(support[a_idx], kind="mergesort")]
    b_idx = b_idx[np.argsort(support[b_idx], kind="mergesort")]
    a_pairs = []
    b_pairs = []
    i = j = 0
    while i < len(a_idx) and j < len(b_idx):
        delta = float(support[a_idx[i]] - support[b_idx[j]])
        if abs(delta) <= caliper:
            a_pairs.append(int(a_idx[i]))
            b_pairs.append(int(b_idx[j]))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return np.asarray(a_pairs, dtype=np.int64), np.asarray(b_pairs, dtype=np.int64)


def _caliper_matched_masks(
    support: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    caliper: float,
) -> tuple:
    a_idx, b_idx = _caliper_matched_pairs(support, group_a, group_b, caliper)
    a_match = np.zeros(len(support), dtype=bool)
    b_match = np.zeros(len(support), dtype=bool)
    a_match[a_idx] = True
    b_match[b_idx] = True
    return a_match, b_match


def _paired_concordance(score: np.ndarray, negative_idx: np.ndarray, positive_idx: np.ndarray) -> float:
    """Concordance within fixed pairs; unlike pooled AUC, pair effects cancel."""
    if len(negative_idx) == 0 or len(negative_idx) != len(positive_idx):
        return float("nan")
    positive, negative = score[positive_idx], score[negative_idx]
    return float(np.mean((positive > negative).astype(np.float64) + 0.5 * (positive == negative)))


def randomized_top_budget(score: np.ndarray, budget: float) -> np.ndarray:
    """Tie-neutral intervention probabilities with an exact global budget.

    Samples above the boundary receive probability one, samples below receive
    zero, and all samples tied at the boundary receive the same fractional
    probability. This avoids arbitrary index-based top-k tie breaking.
    """
    score = np.asarray(score)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("score must be a finite vector")
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must lie in [0, 1]")
    target = float(budget * len(score))
    phi = np.zeros(len(score), dtype=np.float64)
    if target <= 0.0 or len(score) == 0:
        return phi
    if target >= len(score):
        phi.fill(1.0)
        return phi
    order = np.argsort(score, kind="mergesort")[::-1]
    boundary = score[order[int(np.ceil(target)) - 1]]
    above = score > boundary
    tied = score == boundary
    phi[above] = 1.0
    phi[tied] = (target - float(above.sum())) / float(tied.sum())
    return phi


def randomized_fixed_fir(
    score: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
    target_fir: float,
) -> tuple:
    """Best upper-tail recall at an exact FIR, randomizing within score ties."""
    score = np.asarray(score)
    positives = np.asarray(positives, dtype=bool)
    negatives = np.asarray(negatives, dtype=bool)
    if positives.sum() == 0 or negatives.sum() == 0:
        return float("nan"), float("nan")
    order = np.argsort(score, kind="mergesort")[::-1]
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    pos_count = np.add.reduceat(positives[order].astype(np.int64), starts).astype(np.float64)
    neg_count = np.add.reduceat(negatives[order].astype(np.int64), starts).astype(np.float64)
    cum_pos = np.cumsum(pos_count)
    cum_neg = np.cumsum(neg_count)
    target = float(np.clip(target_fir, 0.0, 1.0) * negatives.sum())
    full = int(np.searchsorted(cum_neg, target, side="right"))
    selected_pos = float(cum_pos[full - 1]) if full else 0.0
    selected_neg = float(cum_neg[full - 1]) if full else 0.0
    if full < len(starts):
        fraction = (target - selected_neg) / max(neg_count[full], 1.0)
        selected_pos += fraction * pos_count[full]
        selected_neg += fraction * neg_count[full]
    return selected_neg / negatives.sum(), selected_pos / positives.sum()


def randomized_fixed_recall(
    score: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
    target_recall: float,
) -> tuple:
    """Minimum upper-tail FIR at an exact recall, randomizing within ties."""
    score = np.asarray(score)
    positives = np.asarray(positives, dtype=bool)
    negatives = np.asarray(negatives, dtype=bool)
    if positives.sum() == 0 or negatives.sum() == 0:
        return float("nan"), float("nan")
    order = np.argsort(score, kind="mergesort")[::-1]
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    pos_count = np.add.reduceat(positives[order].astype(np.int64), starts).astype(np.float64)
    neg_count = np.add.reduceat(negatives[order].astype(np.int64), starts).astype(np.float64)
    cum_pos = np.cumsum(pos_count)
    cum_neg = np.cumsum(neg_count)
    target = float(np.clip(target_recall, 0.0, 1.0) * positives.sum())
    if target == 0.0:
        return 0.0, 0.0
    # Stop as soon as recall is reached. Continuing across a cumulative-count
    # plateau would select additional negatives without improving recall.
    full = int(np.searchsorted(cum_pos, target, side="left"))
    selected_pos = float(cum_pos[full - 1]) if full else 0.0
    selected_neg = float(cum_neg[full - 1]) if full else 0.0
    if full < len(starts):
        fraction = (target - selected_pos) / max(pos_count[full], 1.0)
        selected_pos += fraction * pos_count[full]
        selected_neg += fraction * neg_count[full]
    return selected_pos / positives.sum(), selected_neg / negatives.sum()


def operating_audit(
    score: np.ndarray,
    rare_clean: np.ndarray,
    dense_corrupt: np.ndarray,
    budgets=(0.01, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30),
    *,
    fir_targets=(0.05, 0.10, 0.20, 0.25),
    recall_targets=(0.25, 0.50, 0.75),
) -> dict:
    """Budget frontier and fixed-operating-point metrics for REC and DEC."""
    frontier = {}
    for budget in budgets:
        phi = randomized_top_budget(score, float(budget))
        fir = float(phi[rare_clean].mean())
        recall = float(phi[dense_corrupt].mean())
        frontier[f"{float(budget):.2f}"] = {
            "budget": float(budget),
            "rare_clean_fir": fir,
            "dense_corrupt_recall": recall,
            "critical_error": fir + 1.0 - recall,
            "critical_error_lambda": {
                f"{weight:.2f}": float(weight * fir + (1.0 - weight) * (1.0 - recall))
                for weight in (0.25, 0.50, 0.75)
            },
        }
    fixed_fir = {}
    for target in fir_targets:
        fir, recall = randomized_fixed_fir(score, dense_corrupt, rare_clean, target)
        fixed_fir[f"{target:.2f}"] = {"rare_clean_fir": fir, "dense_corrupt_recall": recall}
    fixed_recall = {}
    for target in recall_targets:
        recall, fir = randomized_fixed_recall(score, dense_corrupt, rare_clean, target)
        fixed_recall[f"{target:.2f}"] = {"dense_corrupt_recall": recall, "rare_clean_fir": fir}
    values, counts = np.unique(score, return_counts=True)
    return {
        "budget_frontier": frontier,
        "fixed_rare_clean_fir": fixed_fir,
        "fixed_dense_corrupt_recall": fixed_recall,
        "unique_score_count": int(len(values)),
        "largest_tie_fraction": float(counts.max() / len(score)),
    }


def _standardized_mean_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    pooled = np.sqrt(0.5 * (a.var(axis=0) + b.var(axis=0)))
    return (a.mean(axis=0) - b.mean(axis=0)) / np.maximum(pooled, 1e-12)


def _ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    values = np.sort(np.unique(np.concatenate([a, b])))
    cdf_a = np.searchsorted(a, values, side="right") / len(a)
    cdf_b = np.searchsorted(b, values, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def matching_balance_report(
    support: np.ndarray,
    rare_clean: np.ndarray,
    dense_corrupt: np.ndarray,
    caliper: float,
    covariates: Optional[dict] = None,
) -> dict:
    """Balance and retention diagnostics for fixed support-caliper pairs."""
    rare_idx, dense_idx = _caliper_matched_pairs(
        support, rare_clean, dense_corrupt, caliper=caliper
    )
    support = np.asarray(support)

    def scalar_summary(values, r_idx, d_idx):
        r = np.asarray(values)[r_idx]
        d = np.asarray(values)[d_idx]
        if len(r) == 0 or len(d) == 0:
            return {
                "rare_mean": float("nan"), "dense_mean": float("nan"),
                "smd": float("nan"), "ks": float("nan"),
                "rare_quantiles": [], "dense_quantiles": [],
            }
        return {
            "rare_mean": float(np.mean(r)),
            "dense_mean": float(np.mean(d)),
            "smd": float(_standardized_mean_difference(r, d)[0]),
            "ks": _ks_distance(r, d),
            "rare_quantiles": [float(x) for x in np.quantile(r, (0.1, 0.5, 0.9))],
            "dense_quantiles": [float(x) for x in np.quantile(d, (0.1, 0.5, 0.9))],
        }

    result = {
        "rare_clean_n_before": int(np.sum(rare_clean)),
        "dense_corrupt_n_before": int(np.sum(dense_corrupt)),
        "matched_pair_n": int(len(rare_idx)),
        "rare_clean_retained_fraction": float(len(rare_idx) / max(1, np.sum(rare_clean))),
        "dense_corrupt_retained_fraction": float(len(dense_idx) / max(1, np.sum(dense_corrupt))),
        "support_before": scalar_summary(
            support, np.flatnonzero(rare_clean), np.flatnonzero(dense_corrupt)
        ),
        "support_after": scalar_summary(support, rare_idx, dense_idx),
        "pair_mean_abs_support_gap": float(
            np.mean(np.abs(support[rare_idx] - support[dense_idx]))
        ) if len(rare_idx) else float("nan"),
        "pair_max_abs_support_gap": float(
            np.max(np.abs(support[rare_idx] - support[dense_idx]))
        ) if len(rare_idx) else float("nan"),
        "covariates_after": {},
    }
    for name, values in (covariates or {}).items():
        values = np.asarray(values)
        if values.ndim == 1:
            result["covariates_after"][name] = scalar_summary(values, rare_idx, dense_idx)
        else:
            smd = (
                _standardized_mean_difference(values[rare_idx], values[dense_idx])
                if len(rare_idx) else np.full(values.shape[1], np.nan)
            )
            result["covariates_after"][name] = {
                "dimension": int(values.shape[1]),
                "mean_abs_smd": float(np.mean(np.abs(smd))),
                "rms_smd": float(np.sqrt(np.mean(smd**2))),
                "max_abs_smd": float(np.max(np.abs(smd))),
            }
    return result


def detector_report(
    scores: dict,
    is_rare: np.ndarray,
    is_corrupt: np.ndarray,
    is_dense: np.ndarray,
    support_score: Optional[np.ndarray] = None,
    support_match_mode: str = "range",
    support_match_caliper: float = 0.02,
    include_operating_audit: bool = True,
) -> dict:
    report = {}
    rare_clean = is_rare & (~is_corrupt)
    dense_corrupt = is_dense & is_corrupt
    common_clean = (~is_rare) & (~is_corrupt)
    clean = ~is_corrupt
    matched_support = None
    rare_matched_fixed = None
    dense_matched_fixed = None
    rare_pair_idx = None
    dense_pair_idx = None
    if support_score is not None and rare_clean.any() and dense_corrupt.any():
        if support_match_mode == "caliper":
            rare_pair_idx, dense_pair_idx = _caliper_matched_pairs(
                support_score,
                rare_clean,
                dense_corrupt,
                caliper=support_match_caliper,
            )
            rare_matched_fixed = np.zeros(len(support_score), dtype=bool)
            dense_matched_fixed = np.zeros(len(support_score), dtype=bool)
            rare_matched_fixed[rare_pair_idx] = True
            dense_matched_fixed[dense_pair_idx] = True
        elif support_match_mode == "range":
            lo, hi = _overlap_range(support_score[rare_clean], support_score[dense_corrupt])
            if hi > lo:
                matched_support = (support_score >= lo) & (support_score <= hi)
        else:
            raise ValueError("support_match_mode must be 'range' or 'caliper'")
    for name, score in scores.items():
        threshold = np.quantile(score, 0.88)
        rare_fpr = float((score[rare_clean] >= threshold).mean())
        common_fpr = float((score[common_clean] >= threshold).mean())
        dense_recall = float((score[dense_corrupt] >= threshold).mean())
        report[name] = {
            "common_clean_fpr": common_fpr,
            "rare_clean_fpr": rare_fpr,
            "dense_corrupt_recall": dense_recall,
            "rare_common_fpr_gap": rare_fpr - common_fpr,
            "corruption_auc": _binary_auc(score, is_corrupt),
            "dense_recall_at_rare_fpr_25": _recall_at_fpr(score, dense_corrupt, rare_clean, max_fpr=0.25),
            "rare_fpr_at_dense_recall_50": _fpr_at_recall(score, dense_corrupt, rare_clean, min_recall=0.50),
            "clean_auc_rare_vs_common": _binary_auc(score[clean], is_rare[clean]),
            "rare_dense_auc": _binary_auc(score[rare_clean | dense_corrupt], dense_corrupt[rare_clean | dense_corrupt]),
            "rare_dense_score_overlap": _hist_overlap(score[rare_clean], score[dense_corrupt]),
            "threshold": float(threshold),
        }
        if include_operating_audit:
            report[name]["operating_audit"] = operating_audit(
                score, rare_clean=rare_clean, dense_corrupt=dense_corrupt
            )
        if matched_support is not None or rare_matched_fixed is not None:
            rare_matched = rare_matched_fixed if rare_matched_fixed is not None else rare_clean & matched_support
            dense_matched = dense_matched_fixed if dense_matched_fixed is not None else dense_corrupt & matched_support
            report[name].update(
                {
                    "matched_support_rare_n": float(rare_matched.sum()),
                    "matched_support_dense_n": float(dense_matched.sum()),
                    "matched_support_rare_dense_auc": _binary_auc(
                        score[rare_matched | dense_matched],
                        dense_matched[rare_matched | dense_matched],
                    ),
                    "matched_support_dense_recall_at_rare_fpr_25": _recall_at_fpr(
                        score,
                        dense_matched,
                        rare_matched,
                        max_fpr=0.25,
                    ),
                    "matched_support_rare_fpr_at_dense_recall_50": _fpr_at_recall(
                        score,
                        dense_matched,
                        rare_matched,
                        min_recall=0.50,
                    ),
                }
            )
            if rare_pair_idx is not None:
                report[name].update(
                    {
                        "matched_support_paired_concordance": _paired_concordance(
                            score, rare_pair_idx, dense_pair_idx
                        ),
                        "matched_support_pair_mean_abs_gap": float(
                            np.mean(np.abs(support_score[dense_pair_idx] - support_score[rare_pair_idx]))
                        )
                        if len(rare_pair_idx)
                        else float("nan"),
                        "matched_support_pair_max_abs_gap": float(
                            np.max(np.abs(support_score[dense_pair_idx] - support_score[rare_pair_idx]))
                        )
                        if len(rare_pair_idx)
                        else float("nan"),
                    }
                )
    return report


def robust_scale(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + eps
    z = (x - med) / (1.4826 * mad)
    lo, hi = np.percentile(z, [1, 99])
    return np.clip((z - lo) / (hi - lo + eps), 0.0, 1.0).astype(np.float32)


def fit_conditional_rank_calibrator(
    reference_residual: np.ndarray,
    reference_support: np.ndarray,
    bins: int = 10,
) -> dict:
    """Fit support-bin empirical CDFs for reuse on another dataset or arm."""
    reference_residual = np.asarray(reference_residual, dtype=np.float32)
    reference_support = np.asarray(reference_support, dtype=np.float32)
    if reference_residual.shape != reference_support.shape or reference_residual.ndim != 1:
        raise ValueError("reference_residual and reference_support must be aligned vectors")
    edges = np.quantile(reference_support, np.linspace(0, 1, bins + 1)).astype(np.float32)
    sorted_values = []
    for index in range(bins):
        lo, hi = edges[index], edges[index + 1]
        mask = (reference_support >= lo) & (
            reference_support <= hi if index == bins - 1 else reference_support < hi
        )
        values = np.sort(reference_residual[mask], kind="mergesort")
        if len(values) == 0:
            values = np.sort(reference_residual, kind="mergesort")
        sorted_values.append(values.astype(np.float32))
    return {"edges": edges, "sorted_values": sorted_values}


def apply_conditional_rank_calibrator(
    residual: np.ndarray,
    support: np.ndarray,
    calibrator: dict,
) -> np.ndarray:
    """Map residuals through fixed support-bin empirical CDFs."""
    residual = np.asarray(residual, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)
    edges = np.asarray(calibrator["edges"], dtype=np.float32)
    references = calibrator["sorted_values"]
    if residual.shape != support.shape or residual.ndim != 1:
        raise ValueError("residual and support must be aligned vectors")
    bins = len(edges) - 1
    bin_index = np.searchsorted(edges[1:-1], support, side="right")
    bin_index = np.clip(bin_index, 0, bins - 1)
    output = np.empty_like(residual, dtype=np.float32)
    for index in range(bins):
        mask = bin_index == index
        if not np.any(mask):
            continue
        reference = np.asarray(references[index], dtype=np.float32)
        output[mask] = (
            np.searchsorted(reference, residual[mask], side="right") / (len(reference) + 1.0)
        )
    return output


def knn_support_score(
    features: np.ndarray,
    k: int = 20,
    block: int = 1024,
    exact_max_n: int = 5000,
    projection_dim: int = 8,
) -> np.ndarray:
    x = features.astype(np.float32)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
    n = len(x)
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    if n == 2:
        return np.zeros(n, dtype=np.float32)
    k = min(max(1, k), n - 2)

    # The dense pairwise implementation is convenient for toy experiments but
    # is quadratic in the number of transitions.  D4RL datasets can contain
    # hundreds of thousands to one million rows, so use a deterministic random
    # projection plus a cKDTree for larger datasets.  The score remains a local
    # rarity proxy; benchmark strata are saved once at corruption-injection time
    # so later detector runs do not silently redefine them.
    if n > exact_max_n:
        try:
            from scipy.spatial import cKDTree
        except ImportError as exc:
            raise RuntimeError(
                "scipy is required for scalable kNN support scoring when "
                f"n={n} exceeds exact_max_n={exact_max_n}"
            ) from exc
        if x.shape[1] > projection_dim:
            rng = np.random.default_rng(0)
            projection = rng.normal(size=(x.shape[1], projection_dim)).astype(np.float32)
            projection, _ = np.linalg.qr(projection)
            x_query = (x @ projection[:, :projection_dim]).astype(np.float32)
        else:
            x_query = x
        tree = cKDTree(x_query)
        # Preserve the historical scorer's zero-based `kth=k` convention: after
        # excluding self this is the (k + 1)-th non-self neighbour.
        distances, _ = tree.query(x_query, k=min(k + 2, n), workers=-1)
        kth = distances[:, min(k + 1, distances.shape[1] - 1)].astype(np.float32)
        return robust_scale(np.log1p(kth))

    kth = np.empty(n, dtype=np.float32)
    for start in range(0, n, block):
        end = min(start + block, n)
        d2 = ((x[start:end, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        d2[:, start:end] += np.eye(end - start, dtype=np.float32) * 1e9
        kth[start:end] = np.partition(d2, kth=k, axis=1)[:, k]
    return robust_scale(np.log1p(np.sqrt(kth)))
