"""Locked fidelity kernel on IBM Quantum hardware: task preparation and analysis.

The hardware study changes one thing about the locked confirmation model. The
test-kernel entries between the confirmation participants and the support
vectors are measured on a quantum processor instead of computed exactly. The
fitted SVM, its weights and its intercept stay locked.

Stages that run in the main, locked environment (no Qiskit):

1. ``prepare`` verifies the confirmation receipts and writes a label-free task
   file: feature-map angles, support-vector weights, the intercept and the
   exact kernel.
2. ``analyze`` reads measured (or simulated) counts, applies the
   pre-specified corrections and decision rules, and reads the diagnoses last.
3. ``export`` writes the aggregate report for ``docs/results``.

The Qiskit stages (``dry-run``, ``pilot``, ``run``) are in ``hardware_ibm.py``
and run in the separate ``hardware/`` environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

from quantum_neuro_ml import confirmation_stats as cstats
from quantum_neuro_ml.provenance import digest, recorded_run, write_json

DEFAULT_CONFIG = Path("config/hardware-v1.json")
ENVIRONMENT_FILES = ("pyproject.toml", "uv.lock", "hardware/pyproject.toml", "hardware/uv.lock")
KERNEL, SELF_TEST, SELF_SUPPORT = 0, 1, 2
CORRECTIONS = ("none", "block_mean", "global_mean", "split")


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("version", "source", "circuit", "device", "slots", "budget", "analysis"):
        if key not in config:
            raise ValueError(f"Hardware protocol is missing '{key}'")
    if config["analysis"]["primary_correction"] not in CORRECTIONS:
        raise ValueError("Unknown primary correction")
    return config


def canonical_sha256(path: Path) -> str:
    from quantum_neuro_ml.confirmation import canonical_sha256 as _canonical
    return _canonical(path)


# ---------------------------------------------------------------- reference circuit

def numpy_feature_state(angles: Sequence[float], depth: int = 1, entangle: bool = True) -> np.ndarray:
    """Independent statevector of the angle feature map: H and RY on every qubit, then a ZZ chain.

    Qubit 0 is the most significant bit, matching PennyLane's wire order.
    """
    angles = np.asarray(angles, dtype=np.float64)
    n = len(angles)
    hadamard = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    bits = (np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    z = 1 - 2 * bits
    state = np.zeros(2 ** n, dtype=np.complex128)
    state[0] = 1
    for _ in range(depth):
        layer = np.array([[1]], dtype=np.complex128)
        for a in angles:
            ry = np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]], dtype=np.complex128)
            layer = np.kron(layer, ry @ hadamard)
        state = layer @ state
        if entangle:
            phi = angles[:-1] * angles[1:] / np.pi
            state = state * np.exp(-0.5j * (z[:, :-1] * z[:, 1:] * phi).sum(axis=1))
    return state


def numpy_fidelity(first: Sequence[float], second: Sequence[float], depth: int = 1, entangle: bool = True) -> float:
    overlap = np.vdot(numpy_feature_state(second, depth, entangle), numpy_feature_state(first, depth, entangle))
    return float(abs(overlap) ** 2)


# ---------------------------------------------------------------- stage 1: prepare

def prepare(config_path: Path, output: Path) -> dict:
    from quantum_neuro_ml.baselines import load_research_dataset
    from quantum_neuro_ml.confirmation import design_matrix, load_confirmation_dataset, verify_lock
    from quantum_neuro_ml.data.cohort import DEFAULT_POLICY, CohortPolicy
    from quantum_neuro_ml.quantum_kernels import FidelityKernelSVC, feature_states, fidelity_matrix

    if output.exists() and any(output.iterdir()):
        raise ValueError("Task outputs already exist; choose a new directory")
    config = load_config(config_path)
    source = config["source"]
    confirmation_protocol = Path(source["confirmation_protocol"])
    lock_dir, confirmation = Path(source["lock_dir"]), Path(source["confirmation_dataset"])
    development = Path(source["development_dataset"])
    model_path = lock_dir / "models" / f"{source['model']}.joblib"
    inputs = {"protocol": config_path, "confirmation_protocol": confirmation_protocol, "policy": DEFAULT_POLICY,
              "lock_report": lock_dir / "report.json", "lock_receipt": lock_dir / "run.json", "model": model_path,
              "confirmation_dataset": confirmation, "confirmation_report": confirmation.with_name("report.json"),
              "confirmation_manifest": confirmation.with_name("manifest.csv"), "development_dataset": development,
              "development_report": development.with_name("report.json")}
    with recorded_run(output, {"experiment": "hardware-prepare", "version": config["version"]}, inputs,
                      ENVIRONMENT_FILES) as run:
        if canonical_sha256(confirmation_protocol) != source["confirmation_protocol_canonical_sha256"]:
            raise ValueError("Confirmation protocol differs from the one named by the hardware protocol")
        lock_report = verify_lock(lock_dir, confirmation_protocol)
        if digest(lock_dir / "report.json") != source["lock_report_sha256"]:
            raise ValueError("Lock report differs from the hardware protocol")
        record = next(r for r in lock_report["models"] if r["name"] == source["model"])
        if record["model_sha256"] != source["model_sha256"] or digest(model_path) != source["model_sha256"]:
            raise ValueError("Locked model file differs from the hardware protocol")
        if digest(development) != lock_report["development_dataset_sha256"]:
            raise ValueError("Development dataset differs from the one used for locking")
        arrays, data_report = load_confirmation_dataset(confirmation, confirmation_protocol)
        if data_report["dataset_sha256"] != source["confirmation_dataset_sha256"]:
            raise ValueError("Confirmation dataset differs from the hardware protocol")
        dev_arrays, _ = load_research_dataset(development, CohortPolicy.load(DEFAULT_POLICY))
        model = joblib.load(model_path)
        readout = model.steps[-1][1]
        if not isinstance(readout, FidelityKernelSVC):
            raise ValueError("The named model is not a fidelity-kernel SVM")
        circuit = config["circuit"]
        if (readout.depth, bool(readout.entangle), readout.n_features_in_) != (circuit["depth"], circuit["entangle"], circuit["qubits"]):
            raise ValueError("Locked circuit settings differ from the hardware protocol")
        svc = readout.model_
        support = np.asarray(svc.support_)
        test_angles = np.asarray(model[:-1].transform(design_matrix(arrays)), dtype=np.float64)
        support_angles = np.asarray(model[:-1].transform(design_matrix(dev_arrays)), dtype=np.float64)[support]
        support_states = feature_states(support_angles, readout.depth, readout.entangle)
        if not np.allclose(support_states, readout.training_states_[support], atol=1e-10, rtol=0):
            raise ValueError("Recomputed support-vector states differ from the locked model")
        exact = fidelity_matrix(feature_states(test_angles, readout.depth, readout.entangle), support_states)
        weights, intercept = np.asarray(svc.dual_coef_[0], dtype=np.float64), float(svc.intercept_[0])
        decision = exact @ weights + intercept
        if not np.allclose(decision, model.decision_function(design_matrix(arrays)), atol=1e-10, rtol=0):
            raise ValueError("Support-vector reconstruction does not reproduce the locked decision function")
        check_rows = [(0, 0), (len(test_angles) - 1, len(support) - 1), (len(test_angles) // 2, len(support) // 2)]
        for t, s in check_rows:
            if abs(numpy_fidelity(test_angles[t], support_angles[s], readout.depth, readout.entangle) - exact[t, s]) > 1e-10:
                raise ValueError("Independent numpy circuit differs from the PennyLane kernel")
        prediction = (decision > 0).astype(np.int64)
        task_path = output / "task.npz"
        np.savez(task_path, test_angles=test_angles, support_angles=support_angles, weights=weights,
                 intercept=np.array(intercept), exact_kernel=exact, exact_decision=decision,
                 exact_prediction=prediction, test_subject_ids=np.asarray(arrays["subject_ids"]),
                 support_index=support)
        result = {
            "purpose": "hardware_task", "protocol_version": config["version"],
            "protocol_canonical_sha256": canonical_sha256(config_path), "task_sha256": digest(task_path),
            "model": source["model"], "model_sha256": source["model_sha256"],
            "test_participants": int(len(test_angles)), "support_vectors": int(len(support)),
            "kernel_entries": int(exact.size), "weights_sum": float(weights.sum()), "intercept": intercept,
            "exact_kernel_mean": float(exact.mean()), "exact_kernel_median": float(np.median(exact)),
            "median_abs_decision": float(np.median(np.abs(decision))),
            "exact_predicted_autism": int(prediction.sum()), "labels_included": False,
        }
        return run.finish(result)


def load_task(task_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    report = json.loads((task_dir / "report.json").read_text(encoding="utf-8"))
    run = json.loads((task_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("state") != "complete" or run.get("report_sha256") != digest(task_dir / "report.json"):
        raise ValueError("Task preparation is incomplete or its report differs from the receipt")
    if report.get("purpose") != "hardware_task" or digest(task_dir / "task.npz") != report["task_sha256"]:
        raise ValueError("Task file differs from its report")
    with np.load(task_dir / "task.npz", allow_pickle=False) as archive:
        task = {key: archive[key] for key in archive.files}
    return task, report


# ---------------------------------------------------------------- slot layout

def assign_slots(n_test: int, n_support: int, blocks: int, seed: int) -> dict[str, np.ndarray]:
    """Place every kernel entry and one self circuit per point into (circuit, block) slots at random.

    Empty slots in the last circuit hold extra self circuits of randomly chosen points.
    """
    if blocks < 1:
        raise ValueError("At least one block is required")
    t, s = np.meshgrid(np.arange(n_test), np.arange(n_support), indexing="ij")
    kind = [np.full(t.size, KERNEL), np.full(n_test, SELF_TEST), np.full(n_support, SELF_SUPPORT)]
    first = [t.ravel(), np.arange(n_test), np.arange(n_support)]
    second = [s.ravel(), np.arange(n_test), np.arange(n_support)]
    total = n_test * n_support + n_test + n_support
    circuits = -(-total // blocks)
    rng = np.random.default_rng(seed)
    padding = circuits * blocks - total
    if padding:
        points = rng.integers(0, n_test + n_support, size=padding)
        is_test = points < n_test
        kind.append(np.where(is_test, SELF_TEST, SELF_SUPPORT))
        index = np.where(is_test, points, points - n_test)
        first.append(index)
        second.append(index)
    kind, first, second = (np.concatenate(v).astype(np.int64) for v in (kind, first, second))
    order = rng.permutation(len(kind))
    slot = np.arange(len(kind))
    return {"kind": kind[order], "first": first[order], "second": second[order],
            "circuit": slot // blocks, "block": slot % blocks}


def pilot_slots(n_test: int, n_support: int, blocks: int, circuits: int, seed: int) -> dict[str, np.ndarray]:
    """Self circuits only, so the pilot measures no kernel entry used by the analysis."""
    rng = np.random.default_rng(seed)
    points = rng.integers(0, n_test + n_support, size=circuits * blocks)
    is_test = points < n_test
    index = np.where(is_test, points, points - n_test).astype(np.int64)
    slot = np.arange(len(points))
    return {"kind": np.where(is_test, SELF_TEST, SELF_SUPPORT).astype(np.int64), "first": index, "second": index,
            "circuit": slot // blocks, "block": slot % blocks}


def slot_angles(task: dict[str, np.ndarray], slots: dict[str, np.ndarray]) -> np.ndarray:
    """Angles (slot, half, qubit): the circuit applies U(first), then the inverse of U(second)."""
    test, support = task["test_angles"], task["support_angles"]
    kind, first, second = slots["kind"], slots["first"], slots["second"]
    left = np.where((kind == SELF_SUPPORT)[:, None], support[np.minimum(first, len(support) - 1)],
                    test[np.minimum(first, len(test) - 1)])
    right = np.where((kind == KERNEL)[:, None] | (kind == SELF_SUPPORT)[:, None],
                     support[np.minimum(second, len(support) - 1)], test[np.minimum(second, len(test) - 1)])
    return np.stack([left, right], axis=1)


def exact_slot_values(task: dict[str, np.ndarray], slots: dict[str, np.ndarray]) -> np.ndarray:
    values = np.ones(len(slots["kind"]))
    entry = slots["kind"] == KERNEL
    values[entry] = task["exact_kernel"][slots["first"][entry], slots["second"][entry]]
    return values


def choose_shots(budget: dict, rate: float, overhead: float, circuits: int, remaining: float) -> tuple[int | None, dict]:
    """Largest shot option whose predicted quantum seconds fit the main-run limit and the remaining allowance."""
    jobs = -(-circuits // budget["circuits_per_job"])
    predicted = {str(s): overhead * jobs + rate * circuits * s for s in budget["shot_options"]}
    limit = min(budget["main_limit_seconds"], remaining - budget["reserve_seconds"])
    fitting = [s for s in budget["shot_options"] if predicted[str(s)] <= limit]
    return (max(fitting) if fitting else None), {"predicted_seconds": predicted, "limit_seconds": limit, "jobs": jobs}


# ---------------------------------------------------------------- corrections

def survival(zero_fraction: np.ndarray | float, dim: int) -> np.ndarray | float:
    """Invert K_dev = L * K + (1 - L) / dim at K = 1 (Hubregtsen et al., Eq. 37)."""
    return (np.asarray(zero_fraction) - 1 / dim) / (1 - 1 / dim)


def kernel_matrices(task: dict[str, np.ndarray], slots: dict[str, np.ndarray], zeros: np.ndarray, shots: int,
                    dim: int) -> dict[str, object]:
    """Raw and corrected test-kernel matrices from per-slot all-zero counts."""
    n_test, n_support = task["exact_kernel"].shape
    fraction = zeros / shots
    kind, first, second, block = slots["kind"], slots["first"], slots["second"], slots["block"]
    selfs = kind != KERNEL
    blocks = int(block.max()) + 1
    if np.bincount(block[selfs], minlength=blocks).min() < 5:
        raise ValueError("Every block needs at least five self circuits")
    block_survival = np.array([survival(fraction[selfs & (block == b)].mean(), dim) for b in range(blocks)])
    global_survival = float(survival(fraction[selfs].mean(), dim))
    test_survival = np.array([survival(fraction[(kind == SELF_TEST) & (first == i)].mean(), dim) for i in range(n_test)])
    support_survival = np.array([survival(fraction[(kind == SELF_SUPPORT) & (first == j)].mean(), dim)
                                 for j in range(n_support)])
    if (block_survival <= 0.1).any() or global_survival <= 0.1:
        raise ValueError("Measured survival is too low to correct the kernel")
    entry = kind == KERNEL
    raw = np.full((n_test, n_support), np.nan)
    block_of = np.full((n_test, n_support), -1)
    raw[first[entry], second[entry]] = fraction[entry]
    block_of[first[entry], second[entry]] = block[entry]
    if np.isnan(raw).any():
        raise ValueError("Some kernel entries were not measured")
    lam_block = block_survival[block_of]
    split = np.sqrt(np.clip(np.outer(test_survival, support_survival), 1e-6, None))
    corrected = {
        "none": raw,
        "block_mean": (raw - (1 - lam_block) / dim) / lam_block,
        "global_mean": (raw - (1 - global_survival) / dim) / global_survival,
        "split": (raw - (1 - split) / dim) / split,
    }
    return {"kernels": corrected, "block_survival": block_survival, "global_survival": global_survival,
            "block_of": block_of, "lam_block": lam_block, "point_survival_min": float(min(test_survival.min(), support_survival.min()))}


def decision_values(kernel: np.ndarray, task: dict[str, np.ndarray]) -> np.ndarray:
    return kernel @ task["weights"] + float(task["intercept"])


def excess_variance_ratio(corrected: np.ndarray, exact: np.ndarray, lam: np.ndarray, shots: int, dim: int,
                          rows: np.ndarray | None = None) -> float:
    """Squared error of corrected entries over the variance that fog plus binomial shots alone would give."""
    if rows is not None:
        corrected, exact, lam = corrected[rows], exact[rows], lam[rows]
    noisy = lam * exact + (1 - lam) / dim
    expected = noisy * (1 - noisy) / (shots * lam ** 2)
    return float(((corrected - exact) ** 2).sum() / expected.sum())


def block_fits(raw: np.ndarray, exact: np.ndarray, block_of: np.ndarray, block_survival: np.ndarray, dim: int) -> list[dict]:
    """Diagnostic least-squares fit raw = a * exact + c per block; uses the exact kernel, so it never feeds predictions."""
    fits = []
    for b, lam in enumerate(block_survival):
        mask = block_of == b
        a, c = np.polyfit(exact[mask], raw[mask], 1)
        fits.append({"block": b, "survival_from_self_circuits": float(lam), "slope": float(a), "intercept": float(c),
                     "fog_intercept_for_slope": float((1 - a) / dim), "entries": int(mask.sum())})
    return fits


# ---------------------------------------------------------------- reference simulations

def ideal_reference(task: dict[str, np.ndarray], shots: int, replicates: int, rng: np.random.Generator,
                    labels: np.ndarray | None = None, chunk: int = 50) -> dict[str, np.ndarray]:
    """A noiseless device at the same shot count: binomial test-kernel entries, no correction."""
    exact, baseline = task["exact_kernel"], task["exact_prediction"]
    flips, ba = [], []
    for start in range(0, replicates, chunk):
        count = min(chunk, replicates - start)
        noisy = rng.binomial(shots, exact, size=(count, *exact.shape)) / shots
        values = noisy @ task["weights"] + float(task["intercept"])
        predicted = (values > 0).astype(int)
        flips.extend((predicted != baseline).sum(axis=1).tolist())
        if labels is not None:
            ba.extend(cstats.balanced_accuracy(labels, p) for p in predicted)
    return {"flips": np.asarray(flips), "balanced_accuracy": np.asarray(ba)}


def fog_reference(task: dict[str, np.ndarray], slots: dict[str, np.ndarray], block_survival: np.ndarray, shots: int,
                  replicates: int, rng: np.random.Generator, dim: int) -> dict[str, np.ndarray]:
    """A device whose only errors are per-block fog at the measured survival plus binomial shots.

    Each replicate re-estimates the block survival from its own simulated self circuits and applies the
    block-mean correction, exactly as the analysis does.
    """
    exact = task["exact_kernel"]
    kind, first, second, block = slots["kind"], slots["first"], slots["second"], slots["block"]
    truth = exact_slot_values(task, slots)
    lam_slot = block_survival[block]
    probability = np.clip(lam_slot * truth + (1 - lam_slot) / dim, 0, 1)
    entry = kind == KERNEL
    selfs = ~entry
    blocks = len(block_survival)
    flips, ratios = [], []
    for _ in range(replicates):
        fraction = rng.binomial(shots, probability) / shots
        lam_hat = np.array([survival(fraction[selfs & (block == b)].mean(), dim) for b in range(blocks)])
        lam_entry = lam_hat[block[entry]]
        corrected = np.empty_like(exact)
        corrected[first[entry], second[entry]] = (fraction[entry] - (1 - lam_entry) / dim) / lam_entry
        lam_matrix = np.empty_like(exact)
        lam_matrix[first[entry], second[entry]] = lam_entry
        predicted = (decision_values(corrected, task) > 0).astype(int)
        flips.append(int((predicted != task["exact_prediction"]).sum()))
        ratios.append(excess_variance_ratio(corrected, exact, lam_matrix, shots, dim))
    return {"flips": np.asarray(flips), "excess_variance_ratio": np.asarray(ratios)}


def _percentiles(values: np.ndarray) -> dict[str, float]:
    p = np.percentile(values, [2.5, 50, 97.5])
    return {"p2_5": float(p[0]), "median": float(p[1]), "p97_5": float(p[2]), "mean": float(np.mean(values))}


# ---------------------------------------------------------------- stage 2: analyze

def load_counts(run_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("state") != "complete" or run.get("report_sha256") != digest(run_dir / "report.json"):
        raise ValueError("Counts run is incomplete or its report differs from the receipt")
    if report.get("purpose") not in ("hardware_run", "hardware_dry_run") or digest(run_dir / "slots.npz") != report["slots_sha256"]:
        raise ValueError("Counts file differs from its report")
    with np.load(run_dir / "slots.npz", allow_pickle=False) as archive:
        counts = {key: archive[key] for key in archive.files}
    return counts, report


def analyze(config_path: Path, task_dir: Path, run_dir: Path, output: Path) -> dict:
    from quantum_neuro_ml.confirmation import load_confirmation_dataset

    if output.exists() and any(output.iterdir()):
        raise ValueError("Analysis outputs already exist; choose a new directory")
    config = load_config(config_path)
    source, analysis = config["source"], config["analysis"]
    confirmation = Path(source["confirmation_dataset"])
    inputs = {"protocol": config_path, "task": task_dir / "task.npz", "task_report": task_dir / "report.json",
              "counts": run_dir / "slots.npz", "counts_report": run_dir / "report.json",
              "confirmation_protocol": Path(source["confirmation_protocol"]), "confirmation_dataset": confirmation,
              "confirmation_report": confirmation.with_name("report.json"),
              "confirmation_manifest": confirmation.with_name("manifest.csv")}
    with recorded_run(output, {"experiment": "hardware-analyze", "version": config["version"]}, inputs,
                      ENVIRONMENT_FILES) as run:
        task, task_report = load_task(task_dir)
        counts, counts_report = load_counts(run_dir)
        if counts_report["task_sha256"] != task_report["task_sha256"]:
            raise ValueError("Counts were measured for a different task file")
        if counts_report["protocol_canonical_sha256"] != canonical_sha256(config_path):
            raise ValueError("Counts were measured under a different hardware protocol")
        dim = 2 ** config["circuit"]["qubits"]
        shots = int(counts_report["shots"])
        slots = {key: counts[key] for key in ("kind", "first", "second", "circuit", "block")}
        zeros = counts["histograms"][:, 0]
        matrices = kernel_matrices(task, slots, zeros, shots, dim)
        exact = task["exact_kernel"]
        baseline = task["exact_prediction"]
        rng = np.random.default_rng(analysis["seed"])

        # Label-free outcomes first.
        decisions = {name: decision_values(k, task) for name, k in matrices["kernels"].items()}
        flips = {name: int(((v > 0).astype(int) != baseline).sum()) for name, v in decisions.items()}
        primary = analysis["primary_correction"]
        ratio = excess_variance_ratio(matrices["kernels"]["block_mean"], exact, matrices["lam_block"], shots, dim)
        boot = []
        for _ in range(analysis["bootstrap_replicates"]):
            rows = rng.integers(0, exact.shape[0], size=exact.shape[0])
            boot.append(excess_variance_ratio(matrices["kernels"]["block_mean"], exact, matrices["lam_block"], shots, dim, rows))
        ratio_interval = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        fog = fog_reference(task, slots, matrices["block_survival"], shots, analysis["fog_reference_replicates"], rng, dim)

        # Diagnoses are read only now.
        arrays, _ = load_confirmation_dataset(confirmation, Path(source["confirmation_protocol"]))
        if not np.array_equal(arrays["subject_ids"], task["test_subject_ids"]):
            raise ValueError("Confirmation participants differ from the task file")
        labels = arrays["labels"]
        ideal = ideal_reference(task, shots, analysis["ideal_reference_replicates"], rng, labels)

        margin = analysis["fog_variance_margin"]
        if ratio_interval[1] <= margin:
            kernel_outcome = "consistent_with_fog_and_shots"
        elif ratio_interval[0] > margin:
            kernel_outcome = "noise_beyond_fog"
        else:
            kernel_outcome = "unclear"
        fog_bounds = _percentiles(fog["flips"])
        if flips[primary] > fog_bounds["p97_5"]:
            decision_outcome = "noise_beyond_fog_changes_decisions"
        else:
            decision_outcome = "decisions_consistent_with_fog_and_shots"
        ideal_bounds = _percentiles(ideal["flips"])
        flags = []
        if flips[primary] < ideal_bounds["p2_5"]:
            flags.append("fewer prediction changes than a noiseless device at this shot count; check the data path")

        metrics = {"exact": {"balanced_accuracy": cstats.balanced_accuracy(labels, baseline),
                             "auroc": cstats.auroc(labels, task["exact_decision"])}}
        for name, values in decisions.items():
            predicted = (values > 0).astype(int)
            metrics[name] = {"balanced_accuracy": cstats.balanced_accuracy(labels, predicted),
                             "auroc": cstats.auroc(labels, values), "prediction_changes": flips[name]}
        raw = matrices["kernels"]["none"]
        result = {
            "purpose": "hardware_analysis" if counts_report["purpose"] == "hardware_run" else "hardware_dry_run_analysis",
            "protocol_version": config["version"], "protocol_canonical_sha256": canonical_sha256(config_path),
            "task_sha256": task_report["task_sha256"], "counts_report_sha256": digest(run_dir / "report.json"),
            "counts_source": counts_report["purpose"], "backend": counts_report.get("backend"), "shots": shots,
            "blocks": int(len(matrices["block_survival"])), "test_participants": int(exact.shape[0]),
            "kernel_entries": int(exact.size),
            "outcomes": {"kernel_level": kernel_outcome, "decision_level": decision_outcome, "flags": flags},
            "excess_variance_ratio": {"estimate": ratio, "interval_95": ratio_interval, "margin": margin,
                                      "fog_reference": _percentiles(fog["excess_variance_ratio"])},
            "prediction_changes": {"by_correction": flips, "fog_reference": fog_bounds, "ideal_reference": ideal_bounds},
            "survival": {"global": matrices["global_survival"],
                         "block": _percentiles(matrices["block_survival"]) | {"min": float(matrices["block_survival"].min()),
                                                                           "max": float(matrices["block_survival"].max())},
                         "point_minimum": matrices["point_survival_min"]},
            "kernel_error": {name: {"rmse": float(np.sqrt(np.mean((k - exact) ** 2))), "mean_error": float(np.mean(k - exact))}
                             for name, k in matrices["kernels"].items()},
            "block_fits": block_fits(raw, exact, matrices["block_of"], matrices["block_survival"], dim),
            "metrics": metrics,
            "ideal_reference_balanced_accuracy": _percentiles(ideal["balanced_accuracy"]),
            "replicates": {"bootstrap": analysis["bootstrap_replicates"], "fog_reference": analysis["fog_reference_replicates"],
                           "ideal_reference": analysis["ideal_reference_replicates"]},
            "quantum_seconds": counts_report.get("quantum_seconds"),
        }
        return run.finish(result)


# ---------------------------------------------------------------- export

PUBLIC_PURPOSES = {"hardware_task", "hardware_run", "hardware_dry_run", "hardware_pilot", "hardware_analysis",
                   "hardware_dry_run_analysis"}


def export_public(source: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("Public export already exists; choose a new path")
    run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    report_path = source / "report.json"
    if run.get("state") != "complete" or run.get("report_sha256") != digest(report_path):
        raise ValueError("Source run is incomplete or its report differs from the receipt")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("purpose") not in PUBLIC_PURPOSES:
        raise ValueError("Only hardware-study reports can be exported here")
    public = dict(report, exported_from={"report_sha256": digest(report_path),
                                         "source_snapshot_sha256": run["source_snapshot_sha256"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, public)
    return public


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output-dir", type=Path, required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    a.add_argument("--task-dir", type=Path, required=True)
    a.add_argument("--counts-dir", type=Path, required=True)
    a.add_argument("--output-dir", type=Path, required=True)
    e = sub.add_parser("export")
    e.add_argument("--source", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        result = prepare(args.config, args.output_dir)
    elif args.stage == "analyze":
        result = analyze(args.config, args.task_dir, args.counts_dir, args.output_dir)
    else:
        result = export_public(args.source, args.output)
    print(json.dumps({k: result[k] for k in result if k in ("purpose", "outcomes", "shots", "test_participants", "kernel_entries",
                                                           "support_vectors", "task_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
