import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from quantum_neuro_ml import confirmation as cf
from quantum_neuro_ml.data.cohort import CohortPolicy


QC = "qc_rater_1,qc_anat_rater_2,qc_func_rater_2,qc_anat_rater_3,qc_func_rater_3"


def _metadata(tmp_path: Path) -> tuple[Path, Path]:
    lines = [f"SUB_ID,FILE_ID,SITE_ID,DX_GROUP,AGE_AT_SCAN,SEX,func_mean_fd,{QC}"]
    subject = 1
    # BIG passes the site rule; SMALL has too few controls; LOW fails motion.
    for site, diagnoses, fd in (("BIG", [1] * 10 + [2] * 10, 0.05), ("SMALL", [1] * 10 + [2] * 3, 0.05),
                                ("LOW", [1] * 2 + [2] * 2, 0.5)):
        for diagnosis in diagnoses:
            lines.append(f"{subject},{site}_{subject:07d},{site},{diagnosis},20,1,{fd},OK,OK,OK,OK,OK")
            subject += 1
    lines.append(f"{subject},SMALL_{subject:07d},SMALL,2,20,1,0.05,OK,fail,OK,OK,OK")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("\n".join(lines) + "\n", encoding="utf-8")
    policy = json.loads(Path("config/cohort-v1.json").read_text())
    policy["metadata_sha256"] = hashlib.sha256(metadata.read_bytes()).hexdigest()
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    return metadata, policy_path


def test_pool_contains_only_site_size_exclusions(tmp_path: Path):
    metadata, policy_path = _metadata(tmp_path)
    pool = cf.confirmation_pool(metadata, CohortPolicy.load(policy_path))
    assert {s.site_id for s, _ in pool} == {"SMALL"}
    assert len(pool) == 13 and sum(s.diagnosis == 1 for s, _ in pool) == 10
    expected = {"subjects": 13, "autism": 10, "control": 3, "by_acquisition_group": {"SMALL": [10, 3]}}
    cf.check_expected_pool(pool, expected)
    with pytest.raises(ValueError, match="differs from the protocol"):
        cf.check_expected_pool(pool, dict(expected, subjects=14))


def test_repository_protocol_matches_frozen_pool():
    config = cf.load_config(Path("config/confirmation-v1.json"))
    pool = cf.confirmation_pool(Path("data/metadata/Phenotypic_V1_0b_preprocessed1.csv") , CohortPolicy.load(Path("config/cohort-v1.json"))) \
        if Path("data/metadata/Phenotypic_V1_0b_preprocessed1.csv").exists() else None
    if pool is None:
        pytest.skip("ABIDE metadata is not available locally")
    cf.check_expected_pool(pool, config["pool"]["expected"])


def _synthetic(n_groups: int, per_group: int, seed: int, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    n = n_groups * per_group
    labels = np.tile([0, 1], n // 2)
    groups = np.repeat([f"G{i}" for i in range(n_groups)], per_group)
    edges = rng.normal(size=(n, 12)) + shift
    edges[:, :3] += labels[:, None] * 1.2
    arrays = {"age": rng.uniform(8, 40, n), "sex": rng.choice([1, 2], n), "mean_fd": rng.uniform(0.01, 0.19, n),
              "features": edges}
    return arrays, labels, groups


def _small_config():
    config = copy.deepcopy(json.loads(Path("config/confirmation-v1.json").read_text()))
    experiment = json.loads(Path(config["development"]["experiment_config"]).read_text())
    experiment.update(pca_rank=4, kernel_C=[1.0], logistic_C=[0.1], gamma_factors=[1.0], quantum_depths=[1])
    for model in config["models"]:
        if model["family"] == "forest":
            model["forest"] = {"n_estimators": 20, "max_depth": [2], "min_samples_leaf": [1]}
    return config, experiment


def test_locked_models_share_representations_and_reload_identically(tmp_path: Path):
    pytest.importorskip("pennylane")
    config, experiment = _small_config()
    arrays, labels, groups = _synthetic(6, 12, 1)
    X = cf.design_matrix(arrays)
    specs = [m for m in config["models"] if m.get("dimensions") in (None, 4) and m["seed"] == 42]
    records = cf.fit_locked_models(X, labels, groups, specs, experiment, tmp_path / "models")
    assert {r["name"] for r in records} == {m["name"] for m in specs}
    rule = config["analysis"]["best_classical"]
    best = cf.select_best_classical(records, rule)
    assert best["name"] in {"raw_pca4_logistic_s42", "raw_pca4_rbf_s42", "raw_pca4_laplacian_s42", "raw_pca4_forest_s42"}
    diagnostics = cf.kernel_diagnostics(tmp_path / "models", records, X, labels, rule)
    assert {"raw_pca4_quantum_s42", "raw_pca4_product_s42", "raw_pca4_rbf_s42"} <= set(diagnostics["kernels"])
    assert all(np.isfinite(v) and v > 0 for v in diagnostics["geometric_difference_classical_given_quantum"].values())
    test_arrays, _, _ = _synthetic(2, 10, 9, shift=0.1)
    X_test = cf.design_matrix(test_arrays)
    for record in records:
        model = joblib.load(tmp_path / "models" / record["model_file"])
        values = model.decision_function(X_test)
        np.testing.assert_array_equal(model.predict(X_test), (values > 0).astype(int))
        # Pickled readouts must resolve through the package, never through __main__.
        assert type(model.steps[-1][1]).__module__.startswith(("quantum_neuro_ml.", "sklearn."))
    quantum = joblib.load(tmp_path / "models" / "raw_pca4_quantum_s42.joblib")
    noise = cf.shot_noise_sensitivity(quantum, X_test, np.tile([0, 1], 10), [10, 100000], 3, 0)
    assert noise["by_shots"]["100000"]["mean_fraction_predictions_changed"] <= noise["by_shots"]["10"]["mean_fraction_predictions_changed"]
    with pytest.raises(FileExistsError):
        cf.fit_locked_models(X, labels, groups, specs, experiment, tmp_path / "models")


def test_fixed_sequence_gate_blocks_later_hypotheses():
    config, _ = _small_config()
    names = [h["model"] for h in config["analysis"]["hypotheses"]] + [h.get("comparator") for h in config["analysis"]["hypotheses"]]
    y = np.tile([0, 1], 20)
    outputs = {name: {"prediction": np.zeros(40, dtype=int), "score": np.zeros(40)} for name in names if name}
    groups = np.repeat(list("ABCD"), 10)
    outputs["best"] = {"prediction": np.zeros(40, dtype=int), "score": np.zeros(40)}
    results = cf.evaluate_hypotheses(config, y, groups, outputs, "best")
    assert results[0]["tested"] and results[0]["outcome"] == "failed"
    assert all(not r["tested"] and r["outcome"] == "not_tested" for r in results[1:])
    primary = config["analysis"]["hypotheses"][0]["model"]
    outputs[primary]["prediction"] = y.copy()
    outputs[primary]["score"] = y.astype(float) - 0.5
    results = cf.evaluate_hypotheses(config, y, groups, outputs, "best")
    assert results[0]["outcome"] == "confirmed" and results[1]["tested"]
    # Identical models: interval [0, 0] lies below the +3-point smallest effect of interest.
    assert results[1]["outcome"] == "contradicts_development_effect" and results[2]["outcome"] == "not_tested"
    assert results[2]["resolved_comparator"] == "best"


def test_configuration_rejects_unsafe_changes():
    config, _ = _small_config()
    broken = copy.deepcopy(config)
    broken["analysis"]["hypotheses"][1]["gate"] = "H9"
    with pytest.raises(ValueError, match="gate"):
        cf.validate_config(broken)
    broken = copy.deepcopy(config)
    broken["models"][0]["role"] = "secondary"
    with pytest.raises(ValueError, match="primary"):
        cf.validate_config(broken)


def test_public_export_requires_complete_receipt_and_drops_scan_records(tmp_path: Path):
    from quantum_neuro_ml.provenance import recorded_run
    source = tmp_path / "run"
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}", encoding="utf-8")
    with recorded_run(source, {"experiment": "export-test"}, {"protocol": protocol}) as run:
        run.finish({"purpose": "confirmation_dataset", "scan_records": [{"subject_id": 1}], "included": {"subjects": 1}})
    public = cf.export_public(source, tmp_path / "public.json")
    assert "scan_records" not in public and public["included"] == {"subjects": 1}
    with pytest.raises(ValueError, match="overwrite"):
        cf.export_public(source, tmp_path / "public.json")
    (source / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="receipts"):
        cf.export_public(source, tmp_path / "other.json")
