import numpy as np
import pytest

from quantum_neuro_ml import hardware as hw


def _task(n_test=6, n_support=9, seed=0):
    rng = np.random.default_rng(seed)
    test = rng.uniform(-2.5, 2.5, size=(n_test, 4))
    support = rng.uniform(-2.5, 2.5, size=(n_support, 4))
    exact = np.array([[hw.numpy_fidelity(t, s) for s in support] for t in test])
    weights = rng.normal(size=n_support)
    weights -= weights.mean()
    intercept = 0.05
    decision = exact @ weights + intercept
    return {"test_angles": test, "support_angles": support, "exact_kernel": exact, "weights": weights,
            "intercept": np.array(intercept), "exact_decision": decision,
            "exact_prediction": (decision > 0).astype(int)}


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("entangle", [True, False])
def test_numpy_feature_map_matches_pennylane(depth, entangle):
    pytest.importorskip("pennylane")
    from quantum_neuro_ml.quantum_kernels import feature_states
    angles = np.random.default_rng(3).uniform(-np.pi, np.pi, size=(5, 4))
    reference = feature_states(angles, depth, entangle)
    for row, state in zip(angles, reference):
        assert abs(np.vdot(state, hw.numpy_feature_state(row, depth, entangle))) == pytest.approx(1, abs=1e-12)


def test_slots_cover_every_entry_once_and_pad_with_self_circuits():
    slots = hw.assign_slots(7, 11, 5, seed=1)
    kernel = slots["kind"] == hw.KERNEL
    pairs = set(zip(slots["first"][kernel].tolist(), slots["second"][kernel].tolist()))
    assert len(pairs) == kernel.sum() == 77
    assert len(slots["kind"]) == (slots["circuit"].max() + 1) * 5
    assert set(slots["first"][slots["kind"] == hw.SELF_TEST]) == set(range(7))
    assert set(slots["first"][slots["kind"] == hw.SELF_SUPPORT]) == set(range(11))
    selfs = ~kernel
    assert np.array_equal(slots["first"][selfs], slots["second"][selfs])
    again = hw.assign_slots(7, 11, 5, seed=1)
    assert all(np.array_equal(slots[k], again[k]) for k in slots)


def test_slot_angles_follow_slot_kind():
    task = _task()
    slots = hw.assign_slots(6, 9, 4, seed=2)
    angles = hw.slot_angles(task, slots)
    for k in range(len(slots["kind"])):
        kind, i, j = slots["kind"][k], slots["first"][k], slots["second"][k]
        if kind == hw.KERNEL:
            expected = (task["test_angles"][i], task["support_angles"][j])
        elif kind == hw.SELF_TEST:
            expected = (task["test_angles"][i], task["test_angles"][i])
        else:
            expected = (task["support_angles"][i], task["support_angles"][i])
        assert np.array_equal(angles[k, 0], expected[0]) and np.array_equal(angles[k, 1], expected[1])


def test_block_correction_recovers_exact_kernel_under_block_fog():
    task = _task(12, 18)
    slots = hw.assign_slots(12, 18, 3, seed=4)
    lam = np.array([0.9, 0.8, 0.7])
    truth = hw.exact_slot_values(task, slots)
    shots = 1000
    zeros = shots * (lam[slots["block"]] * truth + (1 - lam[slots["block"]]) / 16)
    matrices = hw.kernel_matrices(task, slots, zeros, shots, 16)
    assert np.allclose(matrices["block_survival"], lam)
    assert np.allclose(matrices["kernels"]["block_mean"], task["exact_kernel"], atol=1e-12)
    assert not np.allclose(matrices["kernels"]["none"], task["exact_kernel"], atol=1e-3)


def test_uniform_fog_moves_decisions_only_through_the_intercept():
    task = _task()
    for lam in (0.9, 0.5):
        foggy = lam * task["exact_kernel"] + (1 - lam) / 16
        b = float(task["intercept"])
        assert np.allclose(hw.decision_values(foggy, task) - b, lam * (task["exact_decision"] - b), atol=1e-12)


def test_excess_variance_ratio_is_near_one_for_fog_and_shots():
    rng = np.random.default_rng(5)
    exact = rng.uniform(0, 1, size=(200, 300))
    lam = np.full_like(exact, 0.85)
    shots = 500
    noisy = rng.binomial(shots, lam * exact + (1 - lam) / 16) / shots
    corrected = (noisy - (1 - lam) / 16) / lam
    assert hw.excess_variance_ratio(corrected, exact, lam, shots, 16) == pytest.approx(1, abs=0.02)


def test_ideal_reference_has_no_changes_at_huge_shot_counts():
    task = _task()
    result = hw.ideal_reference(task, 10 ** 9, 20, np.random.default_rng(6))
    assert result["flips"].max() == 0


def test_shot_rule_picks_the_largest_affordable_option():
    budget = {"circuits_per_job": 250, "shot_options": [500, 1000, 2000, 4000], "main_limit_seconds": 420,
              "reserve_seconds": 60}
    shots, plan = hw.choose_shots(budget, rate=0.00025, overhead=3.0, circuits=1296, remaining=600)
    assert shots == 1000 and plan["jobs"] == 6
    assert hw.choose_shots(budget, rate=0.00025, overhead=3.0, circuits=1296, remaining=200)[0] is None


def test_survival_inverts_fog_at_unit_kernel():
    assert hw.survival(0.85 + 0.15 / 16, 16) == pytest.approx(0.85)
