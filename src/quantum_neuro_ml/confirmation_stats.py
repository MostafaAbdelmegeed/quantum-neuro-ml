"""Exact and resampling statistics for a fixed, one-shot confirmation set."""

from __future__ import annotations

import numpy as np
from scipy import stats


def _binary(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or set(np.unique(values)) != {0, 1}:
        raise ValueError("Expected a one-dimensional vector containing both labels 0 and 1")
    return values.astype(int)


def balanced_accuracy(labels: np.ndarray, predicted: np.ndarray) -> float:
    y, p = _binary(labels), np.asarray(predicted).astype(int)
    return float((np.mean(p[y == 1] == 1) + np.mean(p[y == 0] == 0)) / 2)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    y, s = _binary(labels), np.asarray(scores, dtype=np.float64)
    ranks = stats.rankdata(s)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stratified_bootstrap(labels: np.ndarray, replicates: int, seed: int) -> np.ndarray:
    """Resample participants with replacement within each diagnosis group.

    Fixing class counts keeps balanced accuracy and AUROC defined in every
    replicate and matches the prevalence-invariant metric to the design.
    """
    y = _binary(labels)
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.hstack([rng.choice(positive, (replicates, len(positive))),
                      rng.choice(negative, (replicates, len(negative)))])


def cluster_bootstrap(labels: np.ndarray, groups: np.ndarray, replicates: int, seed: int) -> list[np.ndarray]:
    """Resample whole acquisition groups; skip draws that lack a diagnosis group."""
    y = _binary(labels)
    names = np.unique(groups)
    members = [np.flatnonzero(groups == name) for name in names]
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < replicates:
        chosen = np.concatenate([members[i] for i in rng.integers(0, len(names), len(names))])
        if set(y[chosen]) == {0, 1}:
            draws.append(chosen)
    return draws


def percentile_interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2
    return np.quantile(np.asarray(values, dtype=np.float64), [tail, 1 - tail]).tolist()


def ba_above_chance_exact(labels: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """One-sided label-permutation test of balanced accuracy, computed exactly.

    Permuting labels keeps both the label and prediction margins. With those
    margins fixed, balanced accuracy increases strictly with true positives, so
    the permutation p-value equals the one-sided hypergeometric (Fisher) tail.
    """
    y, p = _binary(labels), np.asarray(predicted).astype(int)
    total, positives, predicted_positive = len(y), int(y.sum()), int(p.sum())
    true_positive = int(np.sum((y == 1) & (p == 1)))
    p_value = float(stats.hypergeom.sf(true_positive - 1, total, positives, predicted_positive))
    return {"balanced_accuracy": balanced_accuracy(y, p), "true_positives": true_positive,
            "predicted_positive": predicted_positive, "one_sided_p": p_value}


def paired_ba_difference_exact(labels: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Exact class-stratified McNemar test for a balanced-accuracy difference.

    Under the null that the two locked models are exchangeable for each
    participant, every discordant pair flips sign with probability 1/2.
    Balanced accuracy weights an autism participant by 1/(2P) and a control by
    1/(2N), so the null distribution is a sum of two independent binomials.
    The mid-p value subtracts half the probability of the observed value
    (Fagerland et al., 2013, recommend mid-p over the exact conditional test).
    """
    y = _binary(labels)
    a = np.asarray(first).astype(int) == y
    b = np.asarray(second).astype(int) == y
    positives, negatives = int(y.sum()), int((1 - y).sum())
    k_pos = int(np.sum((a != b) & (y == 1)))
    k_neg = int(np.sum((a != b) & (y == 0)))
    observed = balanced_accuracy(y, np.where(a, y, 1 - y)) - balanced_accuracy(y, np.where(b, y, 1 - y))
    x_pos, x_neg = np.arange(k_pos + 1), np.arange(k_neg + 1)
    values = ((2 * x_pos[:, None] - k_pos) / (2 * positives) + (2 * x_neg[None, :] - k_neg) / (2 * negatives))
    weights = stats.binom.pmf(x_pos, k_pos, 0.5)[:, None] * stats.binom.pmf(x_neg, k_neg, 0.5)[None, :]
    tolerance = 1e-12
    upper = float(weights[values >= observed - tolerance].sum())
    tied = float(weights[np.abs(values - observed) <= tolerance].sum())
    two_sided = float(min(1.0, weights[np.abs(values) >= abs(observed) - tolerance].sum()))
    return {"difference": float(observed), "discordant_autism": k_pos, "discordant_control": k_neg,
            "first_only_correct": int(np.sum(a & ~b)), "second_only_correct": int(np.sum(b & ~a)),
            "one_sided_p": min(1.0, upper), "one_sided_mid_p": min(1.0, upper - tied / 2), "two_sided_p": two_sided}


def _midrank_components(labels: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    positive, negative = scores[labels == 1], scores[labels == 0]
    m, n = len(positive), len(negative)
    all_ranks = stats.rankdata(np.concatenate([positive, negative]))
    positive_ranks, negative_ranks = stats.rankdata(positive), stats.rankdata(negative)
    v10 = (all_ranks[:m] - positive_ranks) / n
    v01 = 1 - (all_ranks[m:] - negative_ranks) / m
    return float(v10.mean()), v10, v01


def delong_paired(labels: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """DeLong et al. (1988) test for two correlated AUROCs on the same participants."""
    y = _binary(labels)
    auc_a, v10_a, v01_a = _midrank_components(y, np.asarray(first, dtype=np.float64))
    auc_b, v10_b, v01_b = _midrank_components(y, np.asarray(second, dtype=np.float64))
    m, n = len(v10_a), len(v01_a)
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    covariance = s10 / m + s01 / n
    variance = float(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    difference = auc_a - auc_b
    if variance <= 0:
        z = 0.0 if difference == 0 else np.sign(difference) * np.inf
    else:
        z = difference / np.sqrt(variance)
    return {"auroc_first": auc_a, "auroc_second": auc_b, "difference": float(difference),
            "standard_error": float(np.sqrt(max(variance, 0.0))), "z": float(z),
            "one_sided_p": float(stats.norm.sf(z)), "two_sided_p": float(2 * stats.norm.sf(abs(z)))}


def within_group_permutation_ba(labels: np.ndarray, predicted: np.ndarray, groups: np.ndarray,
                                permutations: int, seed: int) -> dict[str, float]:
    """Sensitivity test: permute labels only within acquisition groups (Monte Carlo, +1 corrected)."""
    y, p = _binary(labels), np.asarray(predicted).astype(int)
    observed = balanced_accuracy(y, p)
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    exceed = 0
    shuffled = y.copy()
    for _ in range(permutations):
        for index in members:
            shuffled[index] = rng.permutation(y[index])
        exceed += balanced_accuracy(shuffled, p) >= observed - 1e-12
    return {"balanced_accuracy": observed, "permutations": permutations,
            "one_sided_p": float((exceed + 1) / (permutations + 1))}


def bayesian_bootstrap_difference(labels: np.ndarray, first: np.ndarray, second: np.ndarray,
                                  rope: float, draws: int, seed: int) -> dict[str, float]:
    """Posterior summary of a paired balanced-accuracy difference (Rubin's Bayesian bootstrap).

    Dirichlet(1, ..., 1) weights are drawn separately within each diagnosis so
    that each class keeps half of the balanced-accuracy weight.
    """
    y = _binary(labels)
    a = (np.asarray(first).astype(int) == y).astype(float)
    b = (np.asarray(second).astype(int) == y).astype(float)
    rng = np.random.default_rng(seed)
    differences = np.zeros(draws)
    for label in (0, 1):
        index = np.flatnonzero(y == label)
        weights = rng.dirichlet(np.ones(len(index)), size=draws)
        differences += 0.5 * weights @ (a[index] - b[index])
    return {"rope_half_width": rope, "posterior_mean": float(differences.mean()),
            "credible_95": percentile_interval(differences),
            "probability_above_rope": float(np.mean(differences > rope)),
            "probability_in_rope": float(np.mean(np.abs(differences) <= rope)),
            "probability_below_rope": float(np.mean(differences < -rope))}


def union_interval(*intervals: list[float]) -> list[float]:
    return [float(min(i[0] for i in intervals)), float(max(i[1] for i in intervals))]


def _logistic_fit(x: np.ndarray, y: np.ndarray, offset: np.ndarray, slope: bool) -> np.ndarray:
    design = np.column_stack([np.ones_like(x), x]) if slope else np.ones((len(x), 1))
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        eta = np.clip(design @ beta + offset, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        gradient = design.T @ (y - mu)
        hessian = design.T @ (design * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(hessian + 1e-10 * np.eye(len(beta)), gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def calibration(labels: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Brier score, calibration-in-the-large (intercept with logit offset) and calibration slope."""
    y = _binary(labels).astype(float)
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1 - 1e-12)
    logit = np.log(p / (1 - p))
    intercept = _logistic_fit(logit, y, logit, slope=False)[0]
    slope = _logistic_fit(logit, y, np.zeros_like(logit), slope=True)[1]
    return {"brier": float(np.mean((p - y) ** 2)), "calibration_in_the_large": float(intercept),
            "calibration_slope": float(slope), "mean_predicted": float(p.mean()), "observed_prevalence": float(y.mean())}
