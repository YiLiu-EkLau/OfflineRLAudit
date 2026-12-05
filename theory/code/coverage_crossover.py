import math


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def critical_separations(delta, pi_rare, pi_dense, bias_gap):
    return {
        "raw": delta - bias_gap,
        "conditioned": delta * (1.0 - pi_dense + pi_rare),
        "boundary": delta * (pi_dense - pi_rare),
    }


def gaussian_auc(mean_separation, sigma=1.0):
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return normal_cdf(mean_separation / (math.sqrt(2.0) * sigma))


def crossover_cell(delta, pi_rare, pi_dense, bias_gap, sigma=1.0):
    separation = critical_separations(delta, pi_rare, pi_dense, bias_gap)
    raw_auc = gaussian_auc(separation["raw"], sigma)
    conditioned_auc = gaussian_auc(separation["conditioned"], sigma)
    return {
        **separation,
        "raw_auc": raw_auc,
        "conditioned_auc": conditioned_auc,
        "conditioned_better": conditioned_auc > raw_auc,
        "theorem_predicts_conditioned_better": bias_gap > separation["boundary"],
    }

