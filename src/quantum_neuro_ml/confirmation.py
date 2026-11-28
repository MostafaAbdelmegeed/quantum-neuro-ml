"""Locked, one-shot confirmation on ABIDE I participants excluded only for site size.

Three separate commands keep the stages auditable:

1. ``lock`` fits every pre-specified model on the 432-participant development
   cohort and stores the fitted pipelines with SHA-256 receipts.
2. ``build`` downloads and validates the confirmation participants. It fits
   nothing and reads no model.
3. ``score`` checks both receipts, applies each locked model once, and runs the
   pre-specified analysis from ``config/confirmation-v1.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import sklearn
from joblib import Memory
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from quantum_neuro_ml import confirmation_stats as cstats
from quantum_neuro_ml.baselines import load_research_dataset
from quantum_neuro_ml.data.abide import AbideSubject, build_derivative_url
from quantum_neuro_ml.data.cohort import DEFAULT_METADATA, DEFAULT_POLICY, CohortPolicy, audit_metadata, write_csv
from quantum_neuro_ml.data.connectivity import functional_connectivity, load_roi_timeseries
from quantum_neuro_ml.data.dataset import DEFAULT_RAW
from quantum_neuro_ml.data.smoke import download_derivative
from quantum_neuro_ml.data.splits import acquisition_group
from quantum_neuro_ml.evaluation import ModelPlan
from quantum_neuro_ml.experiments import _logistic, _pipeline, validate_configuration
from quantum_neuro_ml.provenance import digest, recorded_run
from quantum_neuro_ml.readouts import ForestScore, LaplacianSVC


DEFAULT_CONFIG = Path("config/confirmation-v1.json")
DEFAULT_DEVELOPMENT = Path("data/cohort/v1-verified/connectivity.npz")
DEFAULT_CONFIRMATION = Path("data/cohort/confirmation-v1/connectivity.npz")
POOL_REASON = "site_below_minimum"
FAMILIES = ("logistic", "rbf", "laplacian", "forest", "quantum", "product")
CLASSICAL_COMPRESSED = ("logistic", "rbf", "laplacian", "forest")
REPRESENTATIONS = ("raw", "residual", "covariates")
ROLES = ("primary", "key_secondary", "secondary", "sensitivity", "control")


# ---------------------------------------------------------------- configuration

def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    required = ("version", "development", "pool", "lock", "models", "analysis")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Confirmation configuration lacks: {missing}")
    names = [model["name"] for model in config["models"]]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Model names must be distinct and nonempty")
    primaries = [model for model in config["models"] if model["role"] == "primary"]
    if len(primaries) != 1:
        raise ValueError("Exactly one primary model is required")
    for model in config["models"]:
        if model["family"] not in FAMILIES or model["representation"] not in REPRESENTATIONS or model["role"] not in ROLES:
            raise ValueError(f"Unsupported model specification: {model['name']}")
        dims = model.get("dimensions")
        if model["family"] != "logistic" and dims is None:
            raise ValueError("Kernel models require compressed dimensions")
        if dims is not None and (model["representation"] == "covariates" or not isinstance(dims, int) or not 1 <= dims <= 8):
            raise ValueError(f"Invalid dimensions: {model['name']}")
        if not isinstance(model["seed"], int) or not 0 <= model["seed"] < 2 ** 32:
            raise ValueError(f"Invalid seed: {model['name']}")
        if model["family"] == "forest" and set(model.get("forest", {})) != {"n_estimators", "max_depth", "min_samples_leaf"}:
            raise ValueError(f"Forest model lacks its grid: {model['name']}")
    analysis_keys = ("bootstrap_replicates", "cluster_bootstrap_replicates", "bootstrap_seed", "within_site_permutations",
                     "smallest_effect_of_interest_ba_points", "rope_half_width", "decision_rules", "best_classical",
                     "hypotheses", "descriptive_pairs", "shot_noise")
    if any(key not in config["analysis"] for key in analysis_keys):
        raise ValueError("Confirmation analysis section is incomplete")
    hypotheses = config["analysis"]["hypotheses"]
    seen: set[str] = set()
    for hypothesis in hypotheses:
        if hypothesis["model"] not in names or hypothesis.get("comparator", hypothesis["model"]) not in [*names, "best_classical"]:
            raise ValueError(f"Hypothesis references an unknown model: {hypothesis['id']}")
        if hypothesis["test"] not in ("above_chance_exact", "paired_ba_exact"):
            raise ValueError(f"Unsupported hypothesis test: {hypothesis['id']}")
        if hypothesis.get("gate") is not None and hypothesis["gate"] not in seen:
            raise ValueError("A gate must name an earlier hypothesis")
        if not 0 < hypothesis["alpha"] < 0.5:
            raise ValueError("Alpha must lie in (0, 0.5)")
        seen.add(hypothesis["id"])
    if hypotheses[0]["model"] != primaries[0]["name"] or hypotheses[0].get("gate") is not None:
        raise ValueError("The first, ungated hypothesis must test the primary model")


def build_plan(spec: dict, experiment: dict) -> ModelPlan:
    from quantum_neuro_ml.quantum_kernels import FidelityKernelSVC
    settings = dict(experiment, seed=spec["seed"])
    memory = Memory(None, verbose=0)
    dims = spec.get("dimensions")
    kind = spec["representation"]
    if spec["family"] == "logistic":
        model = _logistic(spec["seed"], dual=dims is None and kind != "covariates")
        grid = {"model__C": settings["logistic_C"]}
    elif spec["family"] == "rbf":
        model = SVC(kernel="rbf", class_weight="balanced")
        grid = {"model__C": settings["kernel_C"], "model__gamma": [f / dims for f in settings["gamma_factors"]]}
    elif spec["family"] == "laplacian":
        model = LaplacianSVC()
        grid = {"model__C": settings["kernel_C"], "model__gamma": [f / dims for f in settings["gamma_factors"]]}
    elif spec["family"] == "forest":
        forest = spec["forest"]
        model = ForestScore(n_estimators=forest["n_estimators"], class_weight="balanced", random_state=spec["seed"], n_jobs=1)
        grid = {"model__max_depth": forest["max_depth"], "model__min_samples_leaf": forest["min_samples_leaf"]}
    else:
        model = FidelityKernelSVC(entangle=spec["family"] == "quantum")
        grid = {"model__C": settings["kernel_C"], "model__depth": settings["quantum_depths"]}
    return ModelPlan(spec["name"], _pipeline(kind, model, memory, settings, dims), grid)


def design_matrix(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([arrays["age"], arrays["sex"], arrays["mean_fd"], arrays["features"]])


def canonical_sha256(path: Path) -> str:
    """Hash parsed JSON so line-ending changes across Git checkouts do not alter the receipt."""
    value = json.loads(path.read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _array_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    token = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    token.update(array.tobytes())
    return token.hexdigest()


# ---------------------------------------------------------------- stage 1: lock

def fit_locked_models(X: np.ndarray, labels: np.ndarray, groups: np.ndarray, specs: Sequence[dict],
                      experiment: dict, models_dir: Path, inner_splits: int = 3) -> list[dict]:
    """Select hyperparameters by grouped inner CV, refit on all rows, and save."""
    inner = list(GroupKFold(n_splits=inner_splits).split(X, labels, groups))
    for train, valid in inner:
        if set(groups[train]) & set(groups[valid]):
            raise ValueError("Acquisition-group leakage in inner folds")
        if set(labels[train]) != {0, 1} or set(labels[valid]) != {0, 1}:
            raise ValueError("An inner partition lacks a diagnosis group")
    models_dir.mkdir(parents=True, exist_ok=False)
    records = []
    with threadpool_limits(limits=1):
        for spec in specs:
            plan = build_plan(spec, experiment)
            search = GridSearchCV(plan.estimator, plan.grid, scoring="balanced_accuracy", cv=inner,
                                  refit=True, n_jobs=1, error_score="raise")
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                search.fit(X, labels)
            fitted = search.best_estimator_
            path = models_dir / f"{spec['name']}.joblib"
            joblib.dump(fitted, path)
            diagnostics: dict[str, object] = {
                "convergence_warning_count": sum(issubclass(w.category, ConvergenceWarning) for w in captured),
                "training_representation_sha256": _array_digest(fitted[:-1].transform(X)),
            }
            for name, step in fitted.steps:
                if hasattr(step, "explained_variance_ratio_"):
                    diagnostics[f"{name}_explained_variance_ratio"] = step.explained_variance_ratio_.tolist()
                if hasattr(step, "diagnostics_"):
                    diagnostics[name] = step.diagnostics_
            records.append({
                "name": spec["name"], "specification": spec, "grid": plan.grid,
                "selected_parameters": search.best_params_, "inner_balanced_accuracy": float(search.best_score_),
                "inner_grid_mean_balanced_accuracy": [
                    {"parameters": params, "mean": float(mean)}
                    for params, mean in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])
                ],
                "model_file": path.name, "model_sha256": digest(path), "diagnostics": diagnostics,
            })
            print(f"locked {spec['name']}: {search.best_params_} inner BA={search.best_score_:.3f}", flush=True)
    by_seed: dict[tuple, set[str]] = {}
    for record in records:
        spec = record["specification"]
        if spec.get("dimensions") is not None:
            key = (spec["representation"], spec["dimensions"], spec["seed"])
            by_seed.setdefault(key, set()).add(record["diagnostics"]["training_representation_sha256"])
    if any(len(digests) != 1 for digests in by_seed.values()):
        raise ValueError("Matched compressed models received different training representations")
    return records


def select_best_classical(records: Sequence[dict], rule: dict) -> dict[str, object]:
    """Choose the declared classical comparator with the best inner-CV score (ties: protocol order)."""
    candidates = [r for r in records
                  if r["specification"]["family"] in CLASSICAL_COMPRESSED
                  and r["specification"]["representation"] == rule["representation"]
                  and r["specification"].get("dimensions") == rule["dimensions"]
                  and r["specification"]["seed"] == rule["seed"]]
    if not candidates:
        raise ValueError("No classical comparator matches the best-classical rule")
    best = max(candidates, key=lambda r: (r["inner_balanced_accuracy"], -candidates.index(r)))
    return {"name": best["name"], "inner_balanced_accuracy": best["inner_balanced_accuracy"],
            "candidates": {r["name"]: r["inner_balanced_accuracy"] for r in candidates}}


def _centered_alignment(kernel: np.ndarray, labels: np.ndarray) -> float:
    n = len(kernel)
    center = np.eye(n) - np.ones((n, n)) / n
    centered = center @ kernel @ center
    target = np.outer(2 * labels - 1, 2 * labels - 1).astype(float)
    target = center @ target @ center
    return float(np.sum(centered * target) / (np.linalg.norm(centered) * np.linalg.norm(target)))


def _effective_rank(kernel: np.ndarray) -> float:
    eigenvalues = np.clip(np.linalg.eigvalsh(kernel), 0, None)
    weights = eigenvalues / eigenvalues.sum()
    weights = weights[weights > 0]
    return float(np.exp(-np.sum(weights * np.log(weights))))


def _geometric_difference(classical: np.ndarray, quantum: np.ndarray, regularization: float) -> float:
    """g(K_C || K_Q) from Huang et al. (2021), with both kernels scaled to trace N."""
    n = len(classical)
    k_c = classical * n / np.trace(classical)
    k_q = quantum * n / np.trace(quantum)
    values, vectors = np.linalg.eigh(k_q)
    root = vectors @ np.diag(np.sqrt(np.clip(values, 0, None))) @ vectors.T
    middle = root @ np.linalg.inv(k_c + regularization * np.eye(n)) @ root
    return float(np.sqrt(np.linalg.norm((middle + middle.T) / 2, 2)))


def training_gram(model, X: np.ndarray) -> np.ndarray | None:
    """Training Gram matrix of a fitted kernel pipeline, or None for non-kernel readouts."""
    from quantum_neuro_ml.quantum_kernels import FidelityKernelSVC, fidelity_matrix
    readout = model.steps[-1][1]
    if isinstance(readout, FidelityKernelSVC):
        return fidelity_matrix(readout.training_states_, readout.training_states_)
    if isinstance(readout, LaplacianSVC):
        return laplacian_kernel(readout.training_, gamma=readout.gamma)
    if isinstance(readout, SVC) and readout.kernel == "rbf":
        from sklearn.metrics.pairwise import rbf_kernel
        return rbf_kernel(model[:-1].transform(X), gamma=readout.gamma)
    return None


def kernel_diagnostics(models_dir: Path, records: Sequence[dict], X: np.ndarray, labels: np.ndarray,
                       rule: dict) -> dict[str, object]:
    """Pre-unblinding Gram diagnostics: concentration, alignment and geometric difference."""
    grams = {}
    for record in records:
        spec = record["specification"]
        if spec["family"] in ("quantum", "product", "rbf", "laplacian") and spec["seed"] == rule["seed"]                 and spec["representation"] == rule["representation"] and spec.get("dimensions") == rule["dimensions"]:
            gram = training_gram(joblib.load(models_dir / record["model_file"]), X)
            if gram is not None:
                grams[record["name"]] = gram
    result: dict[str, object] = {"regularization": rule["geometric_difference_regularization"], "kernels": {}}
    for name, gram in grams.items():
        off = gram[~np.eye(len(gram), dtype=bool)]
        result["kernels"][name] = {
            "off_diagonal_mean": float(off.mean()), "off_diagonal_std": float(off.std()),
            "effective_rank": _effective_rank(gram), "centered_target_alignment": _centered_alignment(gram, labels),
        }
    quantum = [n for n in grams if any(r["name"] == n and r["specification"]["family"] == "quantum" for r in records)]
    result["geometric_difference_classical_given_quantum"] = {
        f"{c}_vs_{q}": _geometric_difference(grams[c], grams[q], rule["geometric_difference_regularization"])
        for q in quantum for c in grams if c != q
    }
    return result


def lock(config_path: Path, development: Path, policy_path: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Lock outputs already exist; choose a new directory")
    config = load_config(config_path)
    experiment_path = Path(config["development"]["experiment_config"])
    inputs = {"protocol": config_path, "experiment_config": experiment_path, "policy": policy_path,
              "dataset": development, "dataset_report": development.with_name("report.json"),
              "manifest": development.with_name("manifest.csv")}
    with recorded_run(output, {"experiment": "confirmation-lock", "version": config["version"]}, inputs) as run:
        policy = CohortPolicy.load(policy_path)
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
        validate_configuration(experiment, policy)
        if canonical_sha256(experiment_path) != config["development"]["experiment_config_canonical_sha256"]:
            raise ValueError("Experiment grid file differs from the confirmation protocol")
        arrays, report = load_research_dataset(development, policy)
        if report["dataset_sha256"] != config["development"]["dataset_sha256"]:
            raise ValueError("Development dataset differs from the confirmation protocol")
        X, y, groups = design_matrix(arrays), arrays["labels"], arrays["site_groups"]
        records = fit_locked_models(X, y, groups, config["models"], experiment, output / "models",
                                    config["lock"]["inner_splits"])
        rule = config["analysis"]["best_classical"]
        best = select_best_classical(records, rule)
        diagnostics = kernel_diagnostics(output / "models", records, X, y, rule)
        result = {
            "purpose": "confirmation_lock", "protocol_version": config["version"],
            "protocol_canonical_sha256": canonical_sha256(config_path), "development_dataset_sha256": report["dataset_sha256"],
            "development_subjects": int(len(y)), "development_groups": sorted(map(str, set(groups))),
            "development_subject_ids_sha256": _array_digest(np.sort(arrays["subject_ids"])),
            "inner_cv": f"{config['lock']['inner_splits']}_fold_GroupKFold_over_all_development_groups",
            "python_version": platform.python_version(), "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__, "models": records,
            "best_classical": best, "kernel_diagnostics": diagnostics,
            "development_covariates": {key: {"min": float(arrays[key].min()), "mean": float(arrays[key].mean()),
                                             "max": float(arrays[key].max())} for key in ("age", "mean_fd")}
            | {"sex_code_2": int(np.sum(arrays["sex"] == 2))},
        }
        return run.finish(result)


# ---------------------------------------------------------------- stage 2: build

def _metadata_rows(metadata_path: Path) -> dict[int, dict[str, str]]:
    reader = csv.DictReader(io.StringIO(metadata_path.read_bytes().decode("utf-8-sig")))
    return {int(float(row["SUB_ID"])): row for row in reader}


def confirmation_pool(metadata_path: Path, policy: CohortPolicy) -> list[tuple[AbideSubject, float]]:
    """Participants whose only cohort-v1 exclusion was the acquisition-group size rule."""
    _, decisions, _ = audit_metadata(metadata_path, policy)
    pool_ids = {d["subject_id"] for d in decisions if d["reasons"] == [POOL_REASON]}
    rows = _metadata_rows(metadata_path)
    pool = []
    for subject_id in sorted(pool_ids):
        row = rows[subject_id]
        subject = AbideSubject(subject_id, row["SITE_ID"].strip(), row["FILE_ID"].strip(), int(float(row["DX_GROUP"])),
                               float(row["AGE_AT_SCAN"]), int(float(row["SEX"])))
        pool.append((subject, float(row["func_mean_fd"])))
    return sorted(pool, key=lambda item: (acquisition_group(item[0].site_id), item[0].subject_id))


def pool_counts(pool: Sequence[tuple[AbideSubject, float]]) -> dict[str, object]:
    counts: dict[str, dict[str, int]] = {}
    for subject, _ in pool:
        group = counts.setdefault(acquisition_group(subject.site_id), {"autism": 0, "control": 0, "total": 0})
        group[subject.diagnosis_name] += 1
        group["total"] += 1
    return {"subjects": len(pool), "autism": sum(s.diagnosis == 1 for s, _ in pool),
            "control": sum(s.diagnosis == 2 for s, _ in pool), "by_acquisition_group": dict(sorted(counts.items()))}


def check_expected_pool(pool: Sequence[tuple[AbideSubject, float]], expected: dict) -> dict[str, object]:
    counts = pool_counts(pool)
    observed = {"subjects": counts["subjects"], "autism": counts["autism"], "control": counts["control"],
                "by_acquisition_group": {g: [c["autism"], c["control"]] for g, c in counts["by_acquisition_group"].items()}}
    if observed != expected:
        raise ValueError(f"Confirmation pool differs from the protocol: {observed}")
    return counts


def build(config_path: Path, metadata_path: Path, policy_path: Path, development: Path, raw_dir: Path,
          output: Path, *, offline: bool = False, workers: int = 4) -> dict:
    if (output / "report.json").exists() or (output / "connectivity.npz").exists():
        raise ValueError("Confirmation outputs already exist; use a new output directory")
    config = load_config(config_path)
    inputs = {"protocol": config_path, "metadata": metadata_path, "policy": policy_path,
              "development_dataset": development}
    settings = {"experiment": "confirmation-dataset", "version": config["version"], "offline": offline}
    with recorded_run(output, settings, inputs) as run:
        policy = CohortPolicy.load(policy_path)
        pool = confirmation_pool(metadata_path, policy)
        check_expected_pool(pool, config["pool"]["expected"])
        with np.load(development, allow_pickle=False) as archive:
            development_ids = set(archive["subject_ids"].tolist())
        if development_ids & {s.subject_id for s, _ in pool}:
            raise ValueError("Confirmation participants overlap the development cohort")
        minimum = config["pool"]["min_timepoints"]
        upper = np.triu_indices(200, k=1)

        def process(item):
            subject, fd = item
            path, source_digest = download_derivative(subject, raw_dir, offline=offline)
            record = {"subject_id": subject.subject_id, "source_sha256": source_digest}
            try:
                series = load_roi_timeseries(path)
                record["timepoints"] = int(series.shape[0])
                if series.shape[0] < minimum:
                    return item, None, dict(record, exclusion="scan_below_minimum_timepoints")
                _, fisher = functional_connectivity(series)
            except ValueError as error:
                return item, None, dict(record, exclusion="invalid_roi_signal", detail=str(error))
            return item, fisher[upper], record

        kept, features, records = [], [], []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, (item, edges, record) in enumerate(executor.map(process, pool), 1):
                records.append(record)
                if edges is not None:
                    kept.append(item)
                    features.append(edges)
                if index % 25 == 0 or index == len(pool):
                    print(f"Validated {index}/{len(pool)} scans", flush=True)
        if not kept or {s.diagnosis for s, _ in kept} != {1, 2}:
            raise ValueError("Confirmation set must contain both diagnoses after scan validation")
        output.mkdir(parents=True, exist_ok=True)
        manifest = [{"subject_id": s.subject_id, "site_id": s.site_id, "file_id": s.file_id, "diagnosis": s.diagnosis,
                     "age_at_scan": s.age_at_scan, "sex": s.sex, "acquisition_group": acquisition_group(s.site_id),
                     "mean_fd": fd, "derivative_url": build_derivative_url(s.file_id)} for s, fd in kept]
        write_csv(output / "manifest.csv", manifest, list(manifest[0]))
        dataset_path = output / "connectivity.npz"
        with (output / "connectivity.npz.part").open("wb") as stream:
            np.savez_compressed(
                stream, features=np.stack(features),
                subject_ids=np.array([s.subject_id for s, _ in kept]),
                site_ids=np.array([s.site_id for s, _ in kept]),
                site_groups=np.array([acquisition_group(s.site_id) for s, _ in kept]),
                labels=np.array([int(s.diagnosis == 1) for s, _ in kept]),
                age=np.array([s.age_at_scan for s, _ in kept]),
                sex=np.array([s.sex for s, _ in kept]),
                mean_fd=np.array([fd for _, fd in kept]),
            )
        (output / "connectivity.npz.part").replace(dataset_path)
        exclusions = Counter(r["exclusion"] for r in records if "exclusion" in r)
        report = {
            "purpose": "confirmation_dataset", "protocol_version": config["version"],
            "protocol_canonical_sha256": canonical_sha256(config_path), "policy_sha256": policy.sha256,
            "metadata_sha256": digest(metadata_path), "derivative": "cpac/filt_noglobal/rois_cc200",
            "pool": pool_counts(pool), "scan_exclusions": dict(sorted(exclusions.items())),
            "included": pool_counts(kept), "development_overlap": 0,
            "manifest_sha256": digest(output / "manifest.csv"), "dataset_sha256": digest(dataset_path),
            "feature_count": int(len(upper[0])), "scan_records": records,
        }
        print(f"Confirmation dataset: {len(kept)} participants; exclusions {dict(exclusions)}", flush=True)
        return run.finish(report)


# ---------------------------------------------------------------- stage 3: score

def verify_lock(lock_dir: Path, config_path: Path) -> dict:
    run = json.loads((lock_dir / "run.json").read_text(encoding="utf-8"))
    report_path = lock_dir / "report.json"
    if run.get("state") != "complete" or run.get("report_sha256") != digest(report_path):
        raise ValueError("Lock run is incomplete or its report differs from the receipt")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("purpose") != "confirmation_lock" or report["protocol_canonical_sha256"] != canonical_sha256(config_path):
        raise ValueError("Locked models were not fitted under this confirmation protocol")
    for record in report["models"]:
        if digest(lock_dir / "models" / record["model_file"]) != record["model_sha256"]:
            raise ValueError(f"Locked model file changed: {record['name']}")
    return report


def load_confirmation_dataset(path: Path, config_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    report = json.loads(path.with_name("report.json").read_text(encoding="utf-8"))
    run = json.loads(path.with_name("run.json").read_text(encoding="utf-8"))
    if run.get("state") != "complete" or run.get("report_sha256") != digest(path.with_name("report.json")):
        raise ValueError("Confirmation build is incomplete or its report differs from the receipt")
    if report.get("purpose") != "confirmation_dataset" or report["protocol_canonical_sha256"] != canonical_sha256(config_path):
        raise ValueError("Confirmation dataset was not built under this protocol")
    if digest(path) != report["dataset_sha256"] or digest(path.with_name("manifest.csv")) != report["manifest_sha256"]:
        raise ValueError("Confirmation dataset or manifest checksum differs")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    with path.with_name("manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["subject_id"]) for r in rows] != arrays["subject_ids"].tolist():
        raise ValueError("Confirmation manifest rows do not align with the dataset")
    if not np.array_equal(arrays["labels"], [int(int(r["diagnosis"]) == 1) for r in rows]):
        raise ValueError("Confirmation labels differ from the manifest")
    return arrays, report


def metric_summary(labels: np.ndarray, predicted: np.ndarray, score: np.ndarray, groups: np.ndarray,
                   analysis: dict) -> dict[str, object]:
    y = labels
    ba = cstats.balanced_accuracy(y, predicted)
    area = cstats.auroc(y, score)
    replicates, seed = analysis["bootstrap_replicates"], analysis["bootstrap_seed"]
    draws = cstats.stratified_bootstrap(y, replicates, seed)
    boot_ba = np.array([cstats.balanced_accuracy(y[i], predicted[i]) for i in draws])
    boot_auc = np.array([cstats.auroc(y[i], score[i]) for i in draws])
    clusters = cstats.cluster_bootstrap(y, groups, analysis["cluster_bootstrap_replicates"], seed)
    cluster_ba = np.array([cstats.balanced_accuracy(y[i], predicted[i]) for i in clusters])
    return {
        "balanced_accuracy": ba, "auroc": area,
        "sensitivity": float(np.mean(predicted[y == 1] == 1)), "specificity": float(np.mean(predicted[y == 0] == 0)),
        "balanced_accuracy_95_stratified_bootstrap": cstats.percentile_interval(boot_ba),
        "auroc_95_stratified_bootstrap": cstats.percentile_interval(boot_auc),
        "balanced_accuracy_95_site_cluster_bootstrap": cstats.percentile_interval(cluster_ba),
        "above_chance_exact": cstats.ba_above_chance_exact(y, predicted),
    }


def per_site(labels: np.ndarray, predicted: np.ndarray, groups: np.ndarray) -> dict[str, dict]:
    result = {}
    for group in sorted(map(str, set(groups))):
        mask = groups == group
        y, p = labels[mask], predicted[mask]
        entry = {"n": int(mask.sum()), "autism": int(y.sum()), "control": int((1 - y).sum()),
                 "autism_correct": int(np.sum((y == 1) & (p == 1))), "control_correct": int(np.sum((y == 0) & (p == 0))),
                 "accuracy": float(np.mean(y == p))}
        entry["balanced_accuracy"] = cstats.balanced_accuracy(y, p) if set(y) == {0, 1} else None
        result[group] = entry
    return result


def paired_summary(labels: np.ndarray, first: dict, second: dict, analysis: dict) -> dict[str, object]:
    y = labels
    draws = cstats.stratified_bootstrap(y, analysis["bootstrap_replicates"], analysis["bootstrap_seed"])
    boot = np.array([cstats.balanced_accuracy(y[i], first["prediction"][i]) - cstats.balanced_accuracy(y[i], second["prediction"][i])
                     for i in draws])
    exact = cstats.paired_ba_difference_exact(y, first["prediction"], second["prediction"])
    return {"balanced_accuracy": dict(exact, difference_95_stratified_bootstrap=cstats.percentile_interval(boot)),
            "auroc_delong": cstats.delong_paired(y, first["score"], second["score"])}


def evaluate_hypotheses(config: dict, labels: np.ndarray, groups: np.ndarray, outputs: dict[str, dict],
                        best_classical: str | None = None) -> list[dict]:
    """Fixed-sequence testing with pre-specified outcome categories.

    A hypothesis is tested only if its gate reached a positive outcome
    ("confirmed" or "supported"). The comparator name "best_classical" resolves
    to the classical model chosen by inner cross-validation at lock time.
    """
    analysis = config["analysis"]
    rules = analysis["decision_rules"]
    results: dict[str, dict] = {}
    for hypothesis in analysis["hypotheses"]:
        gate = hypothesis.get("gate")
        tested = gate is None or results[gate]["outcome"] in ("confirmed", "supported")
        model = outputs[hypothesis["model"]]
        entry = dict(hypothesis, tested=tested)
        if hypothesis["test"] == "above_chance_exact":
            test = cstats.ba_above_chance_exact(labels, model["prediction"])
            summary = metric_summary(labels, model["prediction"], model["score"], groups, analysis)
            interval = cstats.union_interval(summary["balanced_accuracy_95_stratified_bootstrap"],
                                             summary["balanced_accuracy_95_site_cluster_bootstrap"])
            entry["conservative_interval_95"] = interval
            if not tested:
                outcome = "not_tested"
            elif test["one_sided_p"] < hypothesis["alpha"] and interval[0] > 0.5:
                outcome = "confirmed"
            elif interval[1] < rules["h1_practical_floor"]:
                outcome = "failed"
            else:
                outcome = "inconclusive"
        else:
            comparator = hypothesis["comparator"]
            if comparator == "best_classical":
                if best_classical is None:
                    raise ValueError("The lock report did not record a best classical comparator")
                comparator = best_classical
            entry["resolved_comparator"] = comparator
            other = outputs[comparator]
            test = cstats.paired_ba_difference_exact(labels, model["prediction"], other["prediction"])
            paired = paired_summary(labels, model, other, analysis)
            interval = paired["balanced_accuracy"]["difference_95_stratified_bootstrap"]
            entry["difference_interval_95"] = interval
            entry["bayesian"] = cstats.bayesian_bootstrap_difference(
                labels, model["prediction"], other["prediction"], analysis["rope_half_width"],
                analysis["bootstrap_replicates"], analysis["bootstrap_seed"])
            if not tested:
                outcome = "not_tested"
            elif test["one_sided_mid_p"] < hypothesis["alpha"]:
                outcome = "supported"
            elif interval[1] < analysis["smallest_effect_of_interest_ba_points"]:
                outcome = "contradicts_development_effect"
            else:
                outcome = "inconclusive_underpowered"
        entry.update(result=test, outcome=outcome)
        results[hypothesis["id"]] = entry
    return list(results.values())


def shot_noise_sensitivity(model, X: np.ndarray, labels: np.ndarray, shots: Sequence[int], repetitions: int,
                           seed: int) -> dict[str, object] | None:
    """Re-score a locked fidelity model with binomially sampled test-kernel entries.

    Each entry k is replaced by Binomial(shots, k) / shots, as for a
    compute-uncompute estimate. The training kernel and SVM stay locked.
    """
    from quantum_neuro_ml.quantum_kernels import FidelityKernelSVC, feature_states, fidelity_matrix
    readout = model.steps[-1][1]
    if not isinstance(readout, FidelityKernelSVC):
        return None
    angles = model[:-1].transform(X)
    exact = fidelity_matrix(feature_states(angles, readout.depth, readout.entangle), readout.training_states_)
    baseline = readout.model_.predict(exact)
    rng = np.random.default_rng(seed)
    result = {}
    for count in shots:
        ba, area, changed = [], [], []
        for _ in range(repetitions):
            noisy = rng.binomial(count, exact) / count
            values = readout.model_.decision_function(noisy)
            predicted = (values > 0).astype(int)
            ba.append(cstats.balanced_accuracy(labels, predicted))
            area.append(cstats.auroc(labels, values))
            changed.append(float(np.mean(predicted != baseline)))
        result[str(count)] = {"balanced_accuracy_mean": float(np.mean(ba)), "balanced_accuracy_sd": float(np.std(ba)),
                              "balanced_accuracy_range": [float(min(ba)), float(max(ba))],
                              "auroc_mean": float(np.mean(area)), "mean_fraction_predictions_changed": float(np.mean(changed))}
    return {"shots": list(shots), "repetitions": repetitions, "by_shots": result}


def score(config_path: Path, lock_dir: Path, confirmation: Path, development: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Confirmation scoring already ran in this directory; the protocol allows one run")
    config = load_config(config_path)
    inputs = {"protocol": config_path, "lock_report": lock_dir / "report.json", "lock_receipt": lock_dir / "run.json",
              "confirmation_dataset": confirmation, "confirmation_report": confirmation.with_name("report.json"),
              "confirmation_manifest": confirmation.with_name("manifest.csv"), "development_dataset": development}
    for model in config["models"]:
        inputs[f"model_{model['name']}"] = lock_dir / "models" / f"{model['name']}.joblib"
    with recorded_run(output, {"experiment": "confirmation-score", "version": config["version"]}, inputs) as run:
        lock_report = verify_lock(lock_dir, config_path)
        arrays, data_report = load_confirmation_dataset(confirmation, config_path)
        with np.load(development, allow_pickle=False) as archive:
            development_ids = archive["subject_ids"]
        if _array_digest(np.sort(development_ids)) != lock_report["development_subject_ids_sha256"]:
            raise ValueError("Development participants differ from those used for locking")
        if set(development_ids.tolist()) & set(arrays["subject_ids"].tolist()):
            raise ValueError("Confirmation participants overlap the development cohort")
        X, y, groups = design_matrix(arrays), arrays["labels"], arrays["site_groups"]
        outputs, rows, summaries = {}, [], {}
        with threadpool_limits(limits=1):
            for record in lock_report["models"]:
                model = joblib.load(lock_dir / "models" / record["model_file"])
                predicted = np.asarray(model.predict(X)).astype(int)
                values = np.asarray(model.decision_function(X), dtype=np.float64)
                if not np.isfinite(values).all() or not np.array_equal(predicted, (values > 0).astype(int)):
                    raise ValueError(f"Locked model returned inconsistent scores: {record['name']}")
                probability = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
                outputs[record["name"]] = {"prediction": predicted, "score": values}
                rows.extend({"model": record["name"], "subject_id": int(i), "acquisition_group": str(g), "label": int(t),
                             "prediction": int(p), "score": float(s),
                             "probability": None if probability is None else float(probability[k])}
                            for k, (i, g, t, p, s) in enumerate(zip(arrays["subject_ids"], groups, y, predicted, values)))
                summaries[record["name"]] = dict(metric_summary(y, predicted, values, groups, config["analysis"]),
                                                 role=record["specification"]["role"],
                                                 calibration=None if probability is None else cstats.calibration(y, probability),
                                                 per_site=per_site(y, predicted, groups))
        best = lock_report["best_classical"]["name"]
        pairs = [(a, best if b == "best_classical" else b) for a, b in config["analysis"]["descriptive_pairs"]]
        comparisons = {f"{a}_minus_{b}": paired_summary(y, outputs[a], outputs[b], config["analysis"]) for a, b in pairs}
        noise = config["analysis"]["shot_noise"]
        shot_results = {}
        for name in noise["models"]:
            record = next(r for r in lock_report["models"] if r["name"] == name)
            shot_results[name] = shot_noise_sensitivity(joblib.load(lock_dir / "models" / record["model_file"]), X, y,
                                                        noise["shots"], noise["repetitions"], noise["seed"])
        primary = next(m["name"] for m in config["models"] if m["role"] == "primary")
        within = cstats.within_group_permutation_ba(y, outputs[primary]["prediction"], groups,
                                                    config["analysis"]["within_site_permutations"],
                                                    config["analysis"]["bootstrap_seed"])
        write_csv(output / "predictions.csv", rows,
                  ["model", "subject_id", "acquisition_group", "label", "prediction", "score", "probability"])
        shift = {"development": lock_report["development_covariates"],
                 "confirmation": {key: {"min": float(arrays[key].min()), "mean": float(arrays[key].mean()),
                                        "max": float(arrays[key].max())} for key in ("age", "mean_fd")}
                 | {"sex_code_2": int(np.sum(arrays["sex"] == 2))}}
        result = {
            "purpose": "confirmation_score", "protocol_version": config["version"], "protocol_canonical_sha256": canonical_sha256(config_path),
            "lock_report_sha256": digest(lock_dir / "report.json"), "confirmation_dataset_sha256": data_report["dataset_sha256"],
            "subjects": int(len(y)), "autism": int(y.sum()), "control": int((1 - y).sum()),
            "acquisition_groups": sorted(map(str, set(groups))), "hypotheses": evaluate_hypotheses(config, y, groups, outputs, best),
            "best_classical": lock_report["best_classical"], "summaries": summaries, "paired_comparisons": comparisons,
            "primary_within_site_permutation": within, "shot_noise_sensitivity": shot_results,
            "kernel_diagnostics_at_lock": lock_report["kernel_diagnostics"], "covariate_shift": shift,
            "predictions_sha256": digest(output / "predictions.csv"),
        }
        return run.finish(result)


# ---------------------------------------------------------------- public export

PUBLIC_PURPOSES = {"confirmation_lock", "confirmation_score", "confirmation_dataset"}


def export_public(source: Path, output: Path) -> dict:
    """Copy a completed run's aggregate report for publication, with its receipt digests.

    Reports hold aggregates and hashes only; per-participant predictions,
    scan records and manifests are dropped or never included.
    """
    run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if run.get("state") != "complete" or run.get("report_sha256") != digest(source / "report.json"):
        raise ValueError("Only complete runs with matching receipts can be exported")
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if report.get("purpose") not in PUBLIC_PURPOSES:
        raise ValueError("Unsupported report for public export")
    public = {key: value for key, value in report.items() if key != "scan_records"}
    public["exported_from"] = {"report_sha256": run["report_sha256"], "run_started_utc": run["started_utc"],
                               "run_finished_utc": run.get("finished_utc"),
                               "source_snapshot_sha256": run["source_snapshot_sha256"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("Public export already exists; refusing to overwrite it")
    output.write_text(json.dumps(public, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return public


# ---------------------------------------------------------------- command line

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    export = sub.add_parser("export")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    for stage in ("pool", "lock", "build", "score"):
        command = sub.add_parser(stage)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
        command.add_argument("--development", type=Path, default=DEFAULT_DEVELOPMENT)
        if stage == "pool":
            command.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
        if stage in ("lock", "build", "score"):
            command.add_argument("--output-dir", type=Path, required=True)
        if stage == "build":
            command.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
            command.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--offline", action="store_true")
        if stage == "score":
            command.add_argument("--lock-dir", type=Path, required=True)
            command.add_argument("--confirmation", type=Path, default=DEFAULT_CONFIRMATION)
    args = parser.parse_args(argv)
    if args.stage == "export":
        export_public(args.source, args.output)
        print(f"Exported {args.output}")
    elif args.stage == "pool":
        pool = confirmation_pool(args.metadata, CohortPolicy.load(args.policy))
        print(json.dumps(pool_counts(pool), indent=2))
    elif args.stage == "lock":
        lock(args.config, args.development, args.policy, args.output_dir)
    elif args.stage == "build":
        build(args.config, args.metadata, args.policy, args.development, args.raw_dir, args.output_dir,
              offline=args.offline, workers=args.workers)
    else:
        score(args.config, args.lock_dir, args.confirmation, args.development, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
