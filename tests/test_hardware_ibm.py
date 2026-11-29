import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_ibm_runtime")

from qiskit.primitives import StatevectorSampler  # noqa: E402

from quantum_neuro_ml import hardware as hw  # noqa: E402
from quantum_neuro_ml import hardware_ibm as ibm  # noqa: E402

CIRCUIT = {"qubits": 4, "depth": 1, "entangle": True, "optimization_level": 1, "seed_transpiler": 7}
RULE = {"max_cz_error": 0.01, "max_readout_error": 0.05, "max_blocks": 24, "min_blocks": 1}


@pytest.mark.parametrize("entangle", [True, False])
def test_qiskit_circuit_matches_numpy_fidelity(entangle):
    rng = np.random.default_rng(1)
    for _ in range(20):
        x, y = rng.uniform(-np.pi, np.pi, size=(2, 4))
        assert ibm.statevector_fidelity(x, y, 1, entangle) == pytest.approx(hw.numpy_fidelity(x, y, 1, entangle), abs=1e-12)


def test_packed_template_reads_each_block_separately():
    task = {"test_angles": np.random.default_rng(2).uniform(-2.5, 2.5, size=(2, 4)),
            "support_angles": np.random.default_rng(3).uniform(-2.5, 2.5, size=(3, 4))}
    task["exact_kernel"] = np.array([[hw.numpy_fidelity(t, s) for s in task["support_angles"]] for t in task["test_angles"]])
    slots = hw.assign_slots(2, 3, 2, seed=4)
    template, first, second = ibm.kernel_template(2, 4, 1, True)
    values = ibm.parameter_values(template, first, second, hw.slot_angles(task, slots), slots)
    shots = 20000
    result = StatevectorSampler(seed=5).run([(template, values)], shots=shots).result()[0]
    zeros = ibm.slot_histograms(ibm.histograms_from(result, 2, 4), slots)[:, 0] / shots
    truth = hw.exact_slot_values(task, slots)
    assert np.all(np.abs(zeros - truth) <= 5 * np.sqrt(np.clip(truth * (1 - truth), 1e-4, None) / shots))


def test_blocks_are_disjoint_non_adjacent_chains_and_transpile_cleanly():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    backend = FakeKingston()
    blocks = ibm.select_blocks(backend, RULE, 4, 1)
    two, readout = ibm.device_errors(backend)
    neighbours = {}
    for a, b in two:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    used = [q for block in blocks for q in block["qubits"]]
    assert len(used) == len(set(used))
    for k, block in enumerate(blocks):
        assert all(tuple(sorted(e)) in two for e in zip(block["qubits"][:-1], block["qubits"][1:]))
        others = {q for j, b in enumerate(blocks) if j != k for q in b["qubits"]}
        assert not any(neighbours[q] & others for q in block["qubits"])
    template, _, _ = ibm.kernel_template(len(blocks), 4, 1, True)
    _, stats = ibm.transpile_blocks(template, backend, blocks, CIRCUIT)
    assert stats["two_qubit_gates_per_block"] == 12
