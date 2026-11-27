import itertools

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from quantum_neuro_ml import confirmation_stats as cs


def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(3)
    y = np.tile([0, 1], 30)
    scores = rng.normal(size=60) + y
    predicted = (scores > 0.5).astype(int)
    assert cs.balanced_accuracy(y, predicted) == pytest.approx(balanced_accuracy_score(y, predicted))
    assert cs.auroc(y, scores) == pytest.approx(roc_auc_score(y, scores))


def test_above_chance_exact_equals_brute_force_label_permutation():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    predicted = np.array([1, 1, 0, 0, 0, 1, 0])
    observed = cs.balanced_accuracy(y, predicted)
    permutations = {tuple(np.array(p)) for p in itertools.permutations(y)}
    null = [cs.balanced_accuracy(np.array(p), predicted) for p in permutations]
    expected = np.mean([value >= observed - 1e-12 for value in null])
    assert cs.ba_above_chance_exact(y, predicted)["one_sided_p"] == pytest.approx(expected)


def test_paired_exact_equals_brute_force_sign_flips():
    rng = np.random.default_rng(11)
    y = np.array([1] * 6 + [0] * 8)
    first = np.where(rng.random(14) < 0.7, y, 1 - y)
    second = np.where(rng.random(14) < 0.55, y, 1 - y)
    result = cs.paired_ba_difference_exact(y, first, second)
    assert result["difference"] == pytest.approx(cs.balanced_accuracy(y, first) - cs.balanced_accuracy(y, second))
    discordant = np.flatnonzero((first == y) != (second == y))
    null = []
    for flips in itertools.product([False, True], repeat=len(discordant)):
        a, b = first.copy(), second.copy()
        for index, flip in zip(discordant, flips):
            if flip:
                a[index], b[index] = second[index], first[index]
        null.append(cs.balanced_accuracy(y, a) - cs.balanced_accuracy(y, b))
    null = np.array(null)
    assert result["one_sided_p"] == pytest.approx(np.mean(null >= result["difference"] - 1e-12))
    assert result["two_sided_p"] == pytest.approx(min(1, np.mean(np.abs(null) >= abs(result["difference"]) - 1e-12)))


def test_identical_models_give_zero_difference_and_unit_p():
    y = np.array([0, 1, 0, 1, 1, 0])
    predicted = np.array([0, 1, 1, 1, 0, 0])
    result = cs.paired_ba_difference_exact(y, predicted, predicted)
    assert result["difference"] == 0 and result["one_sided_p"] == 1 and result["two_sided_p"] == 1


def test_delong_matches_known_properties():
    rng = np.random.default_rng(5)
    y = np.tile([0, 1], 50)
    strong = y * 1.5 + rng.normal(size=100)
    weak = y * 0.3 + rng.normal(size=100)
    result = cs.delong_paired(y, strong, weak)
    assert result["auroc_first"] == pytest.approx(roc_auc_score(y, strong))
    assert result["auroc_second"] == pytest.approx(roc_auc_score(y, weak))
    assert result["difference"] > 0 and result["one_sided_p"] < 0.05
    same = cs.delong_paired(y, strong, strong)
    assert same["difference"] == 0 and same["two_sided_p"] == 1


def test_bootstraps_preserve_classes_and_clusters():
    y = np.array([0] * 5 + [1] * 7)
    draws = cs.stratified_bootstrap(y, 50, 1)
    assert draws.shape == (50, 12)
    assert all(y[row].sum() == 7 for row in draws)
    groups = np.array(list("AAABBBCCCDDD"))
    labels = np.array([0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0])
    for draw in cs.cluster_bootstrap(labels, groups, 30, 2):
        assert set(labels[draw]) == {0, 1}
        assert len(draw) == 12


def test_calibration_recovers_perfect_and_overconfident_models():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    perfect = cs.calibration(y, p)
    assert abs(perfect["calibration_slope"] - 1) < 0.05 and abs(perfect["calibration_in_the_large"]) < 0.05
    logit = np.log(p / (1 - p))
    overconfident = cs.calibration(y, 1 / (1 + np.exp(-2 * logit)))
    assert abs(overconfident["calibration_slope"] - 0.5) < 0.05


def test_mid_p_subtracts_half_the_observed_mass():
    y = np.array([1] * 5 + [0] * 5)
    first = y.copy()
    second = y.copy()
    second[0] = 1 - y[0]
    result = cs.paired_ba_difference_exact(y, first, second)
    # One discordant autism participant: null values are +/- 1/10 with probability 1/2 each.
    assert result["one_sided_p"] == pytest.approx(0.5)
    assert result["one_sided_mid_p"] == pytest.approx(0.25)
