"""Draw the compute-uncompute circuit that estimates one kernel entry on hardware.

The drawing uses readable parameter names. Before saving, the script binds random
angles and checks that the drawn circuit is the same unitary as the template the
hardware run used (``hardware_ibm.append_feature_map``).

    uv run --no-project --python 3.11 --with qiskit==2.6.1 --with matplotlib==3.11.2 \
        --with pylatexenc==2.10 --with scipy --with joblib python scripts/plot_kernel_circuit.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantum_neuro_ml.hardware_ibm import append_feature_map  # noqa: E402

QUBITS = 4
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _name(symbol: str, *indices: int) -> str:
    return symbol + "".join(str(i) for i in indices).translate(SUBSCRIPT)


def display_circuit() -> tuple[QuantumCircuit, list, list, list, list]:
    x = [Parameter(_name("x", i)) for i in range(QUBITS)]
    y = [Parameter(_name("y", i)) for i in range(QUBITS)]
    px = [Parameter(_name("φ", i, i + 1)) for i in range(QUBITS - 1)]
    py = [Parameter(_name("ψ", i, i + 1)) for i in range(QUBITS - 1)]
    circuit = QuantumCircuit(QUBITS, QUBITS)
    circuit.h(range(QUBITS))
    for q in range(QUBITS):
        circuit.ry(x[q], q)
    for q in range(QUBITS - 1):
        circuit.rzz(px[q], q, q + 1)
    circuit.barrier()
    for q in reversed(range(QUBITS - 1)):
        circuit.rzz(-py[q], q, q + 1)
    for q in reversed(range(QUBITS)):
        circuit.ry(-y[q], q)
    circuit.h(range(QUBITS))
    circuit.barrier()
    circuit.measure(range(QUBITS), range(QUBITS))
    return circuit, x, y, px, py


def check(circuit: QuantumCircuit, x: list, y: list, px: list, py: list, trials: int = 20) -> float:
    rng = np.random.default_rng(0)
    unitary = circuit.remove_final_measurements(inplace=False)
    worst = 0.0
    for _ in range(trials):
        a, b = rng.uniform(-math.pi, math.pi, size=(2, QUBITS))
        values = {**dict(zip(x, a)), **dict(zip(y, b)),
                  **{p: a[i] * a[i + 1] / math.pi for i, p in enumerate(px)},
                  **{p: b[i] * b[i + 1] / math.pi for i, p in enumerate(py)}}
        reference = QuantumCircuit(QUBITS)
        append_feature_map(reference, list(range(QUBITS)), list(a), 1, True)
        append_feature_map(reference, list(range(QUBITS)), list(b), 1, True, inverse=True)
        drawn = Operator(unitary.assign_parameters(values)).data
        expected = Operator(reference).data
        worst = max(worst, float(np.abs(drawn - expected).max()))
    if worst > 1e-10:
        raise ValueError(f"Drawn circuit differs from the hardware template by {worst}")
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    circuit, x, y, px, py = display_circuit()
    check(circuit, x, y, px, py)
    figure = circuit.draw("mpl", style={"name": "clifford", "fontsize": 17, "subfontsize": 14}, fold=-1,
                          plot_barriers=True, initial_state=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        figure.savefig(args.output_dir / f"kernel-circuit.{suffix}", dpi=200, bbox_inches="tight", facecolor="white",
                       metadata={"Date": None} if suffix == "svg" else None)


if __name__ == "__main__":
    main()
