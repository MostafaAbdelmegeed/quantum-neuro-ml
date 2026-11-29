"""Qiskit stages of the hardware study: dry run, timing pilot and main run on IBM Quantum.

This module needs the separate ``hardware/`` environment, which pins Qiskit,
Qiskit Aer and Qiskit IBM Runtime without touching the main lockfile:

    uv run --project hardware --locked python -m quantum_neuro_ml.hardware_ibm dry-run ...

Every circuit is a compute-uncompute kernel estimate on one block of four
physical qubits. Many blocks run side by side in one wide circuit, and the
probability of reading 0000 on a block estimates that slot's kernel entry.
The stages never read diagnoses.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

from quantum_neuro_ml.hardware import (DEFAULT_CONFIG, ENVIRONMENT_FILES, KERNEL, assign_slots, canonical_sha256,
                                       choose_shots, exact_slot_values, load_config, load_task, pilot_slots,
                                       slot_angles)
from quantum_neuro_ml.provenance import digest, recorded_run, write_json


# ---------------------------------------------------------------- circuits

def append_feature_map(circuit: QuantumCircuit, qubits: Sequence, angles: Sequence, depth: int, entangle: bool,
                       inverse: bool = False) -> None:
    """H and RY on every qubit, then RZZ(a_i a_{i+1} / pi) along the chain; the PennyLane map in Qiskit gates."""
    operations = []
    for _ in range(depth):
        operations += [("h", None, (q,)) for q in qubits]
        operations += [("ry", a, (q,)) for q, a in zip(qubits, angles)]
        if entangle:
            operations += [("rzz", angles[i] * angles[i + 1] / math.pi, (qubits[i], qubits[i + 1]))
                           for i in range(len(qubits) - 1)]
    if inverse:
        operations = [(name, None if angle is None else -angle, q) for name, angle, q in reversed(operations)]
    for name, angle, q in operations:
        if name == "h":
            circuit.h(*q)
        elif name == "ry":
            circuit.ry(angle, *q)
        else:
            circuit.rzz(angle, *q)


def kernel_template(blocks: int, qubits: int, depth: int, entangle: bool) -> tuple[QuantumCircuit, list, list]:
    """One compute-uncompute kernel circuit per block, each with its own classical register b<k>."""
    register = QuantumRegister(blocks * qubits, "q")
    cregs = [ClassicalRegister(qubits, f"b{b}") for b in range(blocks)]
    circuit = QuantumCircuit(register, *cregs)
    first = [[Parameter(f"x{b:02d}_{i}") for i in range(qubits)] for b in range(blocks)]
    second = [[Parameter(f"y{b:02d}_{i}") for i in range(qubits)] for b in range(blocks)]
    for b in range(blocks):
        wires = register[b * qubits:(b + 1) * qubits]
        append_feature_map(circuit, wires, first[b], depth, entangle)
        circuit.barrier(wires)
        append_feature_map(circuit, wires, second[b], depth, entangle, inverse=True)
    circuit.barrier()
    for b in range(blocks):
        circuit.measure(register[b * qubits:(b + 1) * qubits], cregs[b])
    return circuit, first, second


def statevector_fidelity(first: Sequence[float], second: Sequence[float], depth: int, entangle: bool) -> float:
    circuit = QuantumCircuit(len(first))
    append_feature_map(circuit, list(range(len(first))), list(first), depth, entangle)
    append_feature_map(circuit, list(range(len(first))), list(second), depth, entangle, inverse=True)
    return float(abs(Statevector(circuit).data[0]) ** 2)


def parameter_values(transpiled: QuantumCircuit, first: list, second: list, angles: np.ndarray,
                     slots: dict[str, np.ndarray]) -> np.ndarray:
    """Rows are circuits, columns follow ``transpiled.parameters``; angles are indexed by slot."""
    index = {p.name: k for k, p in enumerate(transpiled.parameters)}
    circuits = int(slots["circuit"].max()) + 1
    values = np.full((circuits, len(index)), np.nan)
    for slot, (c, b) in enumerate(zip(slots["circuit"], slots["block"])):
        for i, p in enumerate(first[b]):
            values[c, index[p.name]] = angles[slot, 0, i]
        for i, p in enumerate(second[b]):
            values[c, index[p.name]] = angles[slot, 1, i]
    if np.isnan(values).any():
        raise ValueError("Some circuit parameters were not assigned")
    return values


# ---------------------------------------------------------------- device and layout

def _undirected_errors(target, gate: str) -> dict[tuple[int, int], float]:
    errors = {}
    for qargs, props in target[gate].items():
        if props is None or props.error is None or len(qargs) != 2:
            continue
        key = tuple(sorted(qargs))
        errors[key] = max(errors.get(key, 0.0), float(props.error))
    return errors


def device_errors(backend) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    target = backend.target
    two = _undirected_errors(target, "cz")
    readout = {qargs[0]: float(p.error) for qargs, p in target["measure"].items() if p is not None and p.error is not None}
    return two, readout


def select_blocks(backend, rule: dict, qubits: int, depth: int) -> list[dict]:
    """Greedy disjoint chains of ``qubits`` physical qubits, best calibration first, with no adjacent blocks."""
    two, readout = device_errors(backend)
    neighbours: dict[int, set[int]] = {}
    for a, b in two:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    paths = set()

    def extend(path):
        if len(path) == qubits:
            paths.add(min(tuple(path), tuple(reversed(path))))
            return
        for n in sorted(neighbours.get(path[-1], ())):
            if n not in path:
                extend(path + [n])

    for q in sorted(neighbours):
        extend([q])
    candidates = []
    for path in paths:
        edges = [tuple(sorted(e)) for e in zip(path[:-1], path[1:])]
        if any(q not in readout or readout[q] > rule["max_readout_error"] for q in path):
            continue
        if any(two[e] > rule["max_cz_error"] for e in edges):
            continue
        uses = 4 * depth
        score = uses * sum(two[e] for e in edges) + sum(readout[q] for q in path)
        candidates.append({"qubits": list(path), "score": score, "cz_errors": [two[e] for e in edges],
                           "readout_errors": [readout[q] for q in path]})
    candidates.sort(key=lambda c: (c["score"], c["qubits"]))
    chosen, blocked = [], set()
    for c in candidates:
        if blocked & set(c["qubits"]):
            continue
        chosen.append(c)
        blocked |= set(c["qubits"])
        for q in c["qubits"]:
            blocked |= neighbours.get(q, set())
        if len(chosen) == rule["max_blocks"]:
            break
    if len(chosen) < rule["min_blocks"]:
        raise ValueError(f"Only {len(chosen)} blocks meet the calibration thresholds")
    return chosen


def choose_backend(service, rule: dict) -> tuple[object, dict[str, float]]:
    medians = {}
    for name in rule["candidates"]:
        backend = service.backend(name)
        if not backend.status().operational:
            continue
        two, _ = device_errors(backend)
        medians[name] = float(np.median(list(two.values())))
    if not medians:
        raise ValueError("No candidate backend is operational")
    best = min(medians, key=lambda n: (medians[n], rule["candidates"].index(n)))
    return service.backend(best), medians


def transpile_blocks(template: QuantumCircuit, backend, blocks: list[dict], circuit: dict) -> tuple[QuantumCircuit, dict]:
    layout = [q for b in blocks for q in b["qubits"]]
    transpiled = transpile(template, backend=backend, initial_layout=layout,
                           optimization_level=circuit["optimization_level"], seed_transpiler=circuit["seed_transpiler"])
    qubits = circuit["qubits"]
    allowed = {tuple(sorted(e)) for b in blocks for e in zip(b["qubits"][:-1], b["qubits"][1:])}
    measured: dict[int, set[int]] = {}
    two_qubit = 0
    for instruction in transpiled.data:
        physical = [transpiled.find_bit(q).index for q in instruction.qubits]
        if instruction.operation.name == "measure":
            register = transpiled.find_bit(instruction.clbits[0]).registers[0][0].name
            measured.setdefault(int(register[1:]), set()).add(physical[0])
        elif len(physical) == 2 and instruction.operation.name != "barrier":
            two_qubit += 1
            if tuple(sorted(physical)) not in allowed:
                raise ValueError("Transpiled circuit uses a two-qubit gate outside the selected blocks")
    for b, block in enumerate(blocks):
        if measured.get(b) != set(block["qubits"]):
            raise ValueError(f"Block {b} is not measured on its selected qubits")
    expected = len(blocks) * (qubits - 1) * 2 * 2 * circuit["depth"] if circuit["entangle"] else 0
    if two_qubit != expected:
        raise ValueError(f"Expected {expected} two-qubit gates, found {two_qubit}")
    stats = {"two_qubit_gates": two_qubit, "two_qubit_gates_per_block": two_qubit // len(blocks),
             "depth": transpiled.depth(), "operations": {k: int(v) for k, v in transpiled.count_ops().items()}}
    return transpiled, stats


def histograms_from(pub_result, blocks: int, qubits: int) -> np.ndarray:
    """(circuit, block, outcome) counts; outcome 0 is the all-zero readout of that block."""
    out = []
    for b in range(blocks):
        bits = getattr(pub_result.data, f"b{b}")
        values = np.asarray(bits.array)[..., -1].astype(np.int64) & ((1 << qubits) - 1)
        out.append(np.stack([np.bincount(row, minlength=1 << qubits) for row in values.reshape(values.shape[0], -1)]))
    return np.stack(out, axis=1)


def slot_histograms(per_circuit: np.ndarray, slots: dict[str, np.ndarray]) -> np.ndarray:
    return per_circuit[slots["circuit"], slots["block"]]


def _usage_seconds(job) -> float | None:
    try:
        metrics = job.metrics()
        seconds = metrics.get("usage", {}).get("quantum_seconds")
        if seconds is not None:
            return float(seconds)
    except Exception:
        pass
    try:
        return float(job.usage())
    except Exception:
        return None


def _service(device: dict):
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(channel=device["channel"], instance=device["instance"])


def _planned_blocks(output: Path, backend, device: dict, circuit: dict) -> list[dict]:
    """Select chains once per run directory; a resumed run reuses them so slots keep their mapping."""
    plan_path = output / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["backend"] != backend.name:
            raise ValueError("Saved chain plan belongs to a different backend")
        return plan["blocks"]
    blocks = select_blocks(backend, device, circuit["qubits"], circuit["depth"])
    write_json(plan_path, {"backend": backend.name, "blocks": blocks})
    return blocks


def _calibration(backend, blocks: list[dict]) -> dict:
    properties = backend.properties()
    return {"backend": backend.name, "calibration_utc": None if properties is None else str(properties.last_update_date),
            "blocks": blocks}


# ---------------------------------------------------------------- dry run (simulators only)

def dry_run(config_path: Path, task_dir: Path, output: Path) -> dict:
    """Check circuits against the exact kernel, then simulate the full run under the device's calibration noise.

    Reads calibration data from IBM (no quantum time); runs everything on local simulators.
    """
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.primitives import SamplerV2 as AerSampler

    if output.exists() and any(output.iterdir()):
        raise ValueError("Dry-run outputs already exist; choose a new directory")
    config = load_config(config_path)
    circuit, device, analysis = config["circuit"], config["device"], config["analysis"]
    inputs = {"protocol": config_path, "task": task_dir / "task.npz", "task_report": task_dir / "report.json"}
    with recorded_run(output, {"experiment": "hardware-dry-run", "version": config["version"]}, inputs,
                      ENVIRONMENT_FILES) as run:
        task, task_report = load_task(task_dir)
        rng = np.random.default_rng(config["slots"]["assignment_seed"])
        sample = [(int(t), int(s)) for t, s in zip(rng.integers(0, task["exact_kernel"].shape[0], 200),
                                                    rng.integers(0, task["exact_kernel"].shape[1], 200))]
        parity = max(abs(statevector_fidelity(task["test_angles"][t], task["support_angles"][s], circuit["depth"],
                                              circuit["entangle"]) - task["exact_kernel"][t, s]) for t, s in sample)
        if parity > 1e-10:
            raise ValueError(f"Qiskit circuit differs from the exact kernel by {parity}")
        service = _service(device)
        backend, medians = choose_backend(service, device)
        blocks = select_blocks(backend, device, circuit["qubits"], circuit["depth"])
        n_test, n_support = task["exact_kernel"].shape
        slots = assign_slots(n_test, n_support, len(blocks), config["slots"]["assignment_seed"])
        angles = slot_angles(task, slots)
        template, first, second = kernel_template(len(blocks), circuit["qubits"], circuit["depth"], circuit["entangle"])
        wide, stats = transpile_blocks(template, backend, blocks, circuit)
        values = parameter_values(wide, first, second, angles, slots)

        # Noiseless wide-circuit check of packing, layout and readout parsing.
        check_shots, check_circuits = analysis["dry_run_check_shots"], analysis["dry_run_check_circuits"]
        ideal = AerSampler(seed=analysis["seed"], options={"backend_options": {"method": "matrix_product_state"}})
        result = ideal.run([(wide, values[:check_circuits])], shots=check_shots).result()[0]
        check = histograms_from(result, len(blocks), circuit["qubits"])[..., 0] / check_shots
        in_check = slots["circuit"] < check_circuits
        truth = exact_slot_values(task, slots)[in_check]
        measured = check[slots["circuit"][in_check], slots["block"][in_check]]
        z = np.abs(measured - truth) / np.sqrt(np.clip(truth * (1 - truth), 1e-4, None) / check_shots)
        if z.max() > 5:
            raise ValueError(f"Noiseless wide-circuit check failed (max z = {z.max():.1f})")

        # Noisy simulation, one block at a time with that block's calibrated noise; no crosstalk.
        noise = NoiseModel.from_backend(backend)
        noisy = AerSampler(seed=analysis["seed"], options={"backend_options": {"method": "density_matrix",
                                                                                "noise_model": noise}})
        shots = analysis["dry_run_shots"]
        single, f1, s1 = kernel_template(1, circuit["qubits"], circuit["depth"], circuit["entangle"])
        histograms = np.zeros((len(slots["kind"]), 1 << circuit["qubits"]), dtype=np.int64)
        for b, block in enumerate(blocks):
            narrow, _ = transpile_blocks(single, backend, [block], circuit)
            members = np.flatnonzero(slots["block"] == b)
            local = {"circuit": np.arange(len(members)), "block": np.zeros(len(members), dtype=np.int64)}
            local_values = parameter_values(narrow, f1, s1, angles[members], local)
            pub = noisy.run([(narrow, local_values)], shots=shots).result()[0]
            histograms[members] = histograms_from(pub, 1, circuit["qubits"])[:, 0]
        np.savez(output / "slots.npz", histograms=histograms, **slots)
        result = {
            "purpose": "hardware_dry_run", "protocol_version": config["version"],
            "protocol_canonical_sha256": canonical_sha256(config_path), "task_sha256": task_report["task_sha256"],
            "slots_sha256": digest(output / "slots.npz"), "shots": shots, "backend": backend.name,
            "backend_median_cz_error": medians, "calibration": _calibration(backend, blocks), "circuit_stats": stats,
            "circuits": int(values.shape[0]), "slots": int(len(slots["kind"])),
            "kernel_slots": int((slots["kind"] == KERNEL).sum()), "parity_max_error": parity,
            "noiseless_check": {"circuits": check_circuits, "shots": check_shots, "max_z": float(z.max())},
            "noise_model": "qiskit_aer NoiseModel.from_backend, per block, density matrix",
        }
        return run.finish(result)


# ---------------------------------------------------------------- hardware stages

def _sampler(backend, budget: dict):
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    return sampler


def _submit_and_collect(service, sampler, wide: QuantumCircuit, values: np.ndarray, shots: int, per_job: int,
                        blocks: int, qubits: int, output: Path, max_seconds: float | None) -> tuple[np.ndarray, list[dict]]:
    """Submit each chunk once, writing its job ID before waiting; a rerun collects instead of resubmitting."""
    ledger_path = output / "jobs.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else []
    chunks = [(start, min(start + per_job, len(values))) for start in range(0, len(values), per_job)]
    if [tuple(j["range"]) for j in ledger] != chunks[:len(ledger)] or any(j["shots"] != shots for j in ledger):
        raise ValueError("Existing job ledger does not match this run's job plan")
    if max_seconds is not None:
        sampler.options.max_execution_time = int(math.ceil(max_seconds))
    jobs = {}
    for start, stop in chunks[len(ledger):]:
        job = sampler.run([(wide, values[start:stop])], shots=shots)
        jobs[job.job_id()] = job
        ledger.append({"job_id": job.job_id(), "range": [start, stop], "shots": shots})
        write_json(ledger_path, ledger)
    per_circuit = np.zeros((len(values), blocks, 1 << qubits), dtype=np.int64)
    for entry in ledger:
        job = jobs.get(entry["job_id"]) or service.job(entry["job_id"])
        pub = job.result()[0]
        start, stop = entry["range"]
        per_circuit[start:stop] = histograms_from(pub, blocks, qubits)
        entry["quantum_seconds"] = _usage_seconds(job)
        entry["status"] = str(job.status())
        write_json(ledger_path, ledger)
    return per_circuit, ledger


def pilot(config_path: Path, task_dir: Path, output: Path) -> dict:
    """Time two small jobs of self circuits to fit quantum seconds = overhead + rate * circuits * shots."""
    config = load_config(config_path)
    circuit, device, budget = config["circuit"], config["device"], config["budget"]
    inputs = {"protocol": config_path, "task": task_dir / "task.npz", "task_report": task_dir / "report.json"}
    with recorded_run(output, {"experiment": "hardware-pilot", "version": config["version"]}, inputs,
                      ENVIRONMENT_FILES) as run:
        task, task_report = load_task(task_dir)
        service = _service(device)
        plan_path = output / "plan.json"
        if plan_path.exists():
            backend = service.backend(json.loads(plan_path.read_text(encoding="utf-8"))["backend"])
            medians = {}
        else:
            backend, medians = choose_backend(service, device)
        blocks = _planned_blocks(output, backend, device, circuit)
        template, first, second = kernel_template(len(blocks), circuit["qubits"], circuit["depth"], circuit["entangle"])
        wide, stats = transpile_blocks(template, backend, blocks, circuit)
        n_test, n_support = task["exact_kernel"].shape
        sampler = _sampler(backend, budget)
        jobs = []
        for k, spec in enumerate(budget["pilot"]["jobs"]):
            slots = pilot_slots(n_test, n_support, len(blocks), spec["circuits"], config["slots"]["pilot_seed"] + k)
            values = parameter_values(wide, first, second, slot_angles(task, slots), slots)
            job_dir = output / f"job{k}"
            job_dir.mkdir(exist_ok=True)
            per_circuit, ledger = _submit_and_collect(service, sampler, wide, values, spec["shots"], spec["circuits"], len(blocks),
                                                      circuit["qubits"], job_dir, budget["pilot"]["max_seconds_per_job"])
            zeros = slot_histograms(per_circuit, slots)[:, 0] / spec["shots"]
            jobs.append({"circuits": spec["circuits"], "shots": spec["shots"], "job_id": ledger[0]["job_id"],
                         "quantum_seconds": ledger[0]["quantum_seconds"], "self_zero_fraction_mean": float(zeros.mean()),
                         "self_zero_fraction_min": float(zeros.min())})
        if any(j["quantum_seconds"] is None for j in jobs):
            raise RuntimeError("Job usage was not reported; the shot rule cannot be applied")
        x = np.array([j["circuits"] * j["shots"] for j in jobs], dtype=float)
        y = np.array([j["quantum_seconds"] for j in jobs], dtype=float)
        rate, overhead = np.polyfit(x, y, 1) if len(set(x)) > 1 else (y[0] / x[0], 0.0)
        result = {
            "purpose": "hardware_pilot", "protocol_version": config["version"],
            "protocol_canonical_sha256": canonical_sha256(config_path), "task_sha256": task_report["task_sha256"],
            "backend": backend.name, "backend_median_cz_error": medians, "calibration": _calibration(backend, blocks),
            "circuit_stats": stats, "jobs": jobs, "seconds_per_circuit_shot": float(max(rate, 0.0)),
            "seconds_overhead_per_job": float(max(overhead, 0.0)),
            "quantum_seconds": float(y.sum()),
        }
        return run.finish(result)


def run_main(config_path: Path, task_dir: Path, pilot_dir: Path, output: Path) -> dict:
    config = load_config(config_path)
    circuit, device, budget = config["circuit"], config["device"], config["budget"]
    inputs = {"protocol": config_path, "task": task_dir / "task.npz", "task_report": task_dir / "report.json",
              "pilot_report": pilot_dir / "report.json", "pilot_receipt": pilot_dir / "run.json"}
    with recorded_run(output, {"experiment": "hardware-run", "version": config["version"]}, inputs,
                      ENVIRONMENT_FILES) as run:
        task, task_report = load_task(task_dir)
        pilot_report = json.loads((pilot_dir / "report.json").read_text(encoding="utf-8"))
        pilot_run = json.loads((pilot_dir / "run.json").read_text(encoding="utf-8"))
        if pilot_run.get("state") != "complete" or pilot_run.get("report_sha256") != digest(pilot_dir / "report.json"):
            raise ValueError("Pilot is incomplete or its report differs from the receipt")
        if pilot_report["protocol_canonical_sha256"] != canonical_sha256(config_path):
            raise ValueError("Pilot ran under a different hardware protocol")
        if pilot_report["task_sha256"] != task_report["task_sha256"]:
            raise ValueError("Pilot ran on a different task file")
        service = _service(device)
        backend = service.backend(pilot_report["backend"])
        blocks = _planned_blocks(output, backend, device, circuit)
        n_test, n_support = task["exact_kernel"].shape
        slots = assign_slots(n_test, n_support, len(blocks), config["slots"]["assignment_seed"])
        template, first, second = kernel_template(len(blocks), circuit["qubits"], circuit["depth"], circuit["entangle"])
        wide, stats = transpile_blocks(template, backend, blocks, circuit)
        values = parameter_values(wide, first, second, slot_angles(task, slots), slots)
        usage = service.usage()
        remaining = float(usage.get("usage_remaining_seconds", 0))
        ledger_path = output / "jobs.json"
        if ledger_path.exists():
            shots = json.loads(ledger_path.read_text(encoding="utf-8"))[0]["shots"]
            plan = {"resumed": True}
        else:
            shots, plan = choose_shots(budget, pilot_report["seconds_per_circuit_shot"],
                                       pilot_report["seconds_overhead_per_job"], len(values), remaining)
            if shots is None:
                raise RuntimeError(f"No shot option fits the remaining budget: {plan}")
        per_job_seconds = (pilot_report["seconds_overhead_per_job"]
                           + pilot_report["seconds_per_circuit_shot"] * budget["circuits_per_job"] * shots)
        sampler = _sampler(backend, budget)
        per_circuit, ledger = _submit_and_collect(service, sampler, wide, values, shots, budget["circuits_per_job"], len(blocks),
                                                  circuit["qubits"], output, budget["max_execution_time_factor"] * per_job_seconds)
        np.savez(output / "slots.npz", histograms=slot_histograms(per_circuit, slots), **slots)
        seconds = [j.get("quantum_seconds") for j in ledger]
        result = {
            "purpose": "hardware_run", "protocol_version": config["version"],
            "protocol_canonical_sha256": canonical_sha256(config_path), "task_sha256": task_report["task_sha256"],
            "pilot_report_sha256": digest(pilot_dir / "report.json"), "slots_sha256": digest(output / "slots.npz"),
            "shots": int(shots), "shot_plan": plan, "remaining_seconds_before": remaining, "backend": backend.name,
            "calibration": _calibration(backend, blocks), "circuit_stats": stats, "circuits": int(len(values)),
            "slots": int(len(slots["kind"])), "kernel_slots": int((slots["kind"] == KERNEL).sum()),
            "jobs": ledger, "quantum_seconds": None if None in seconds else float(sum(seconds)),
        }
        return run.finish(result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("dry-run", "pilot", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--task-dir", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        if name == "run":
            p.add_argument("--pilot-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == "dry-run":
        result = dry_run(args.config, args.task_dir, args.output_dir)
    elif args.stage == "pilot":
        result = pilot(args.config, args.task_dir, args.output_dir)
    else:
        result = run_main(args.config, args.task_dir, args.pilot_dir, args.output_dir)
    keep = ("purpose", "backend", "shots", "circuits", "slots", "quantum_seconds", "circuit_stats",
            "seconds_per_circuit_shot", "seconds_overhead_per_job", "noiseless_check", "parity_max_error")
    print(json.dumps({k: result[k] for k in keep if k in result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
