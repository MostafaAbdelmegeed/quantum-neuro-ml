"""Independently audit the locked one-shot confirmation outputs.

The audit re-reads receipts, re-predicts every participant from the locked
model files, recomputes metrics with separate code, and re-derives the exact
hypothesis tests with SciPy routines that the scoring code does not use.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binom, fisher_exact, mannwhitneyu

from quantum_neuro_ml.provenance import recorded_run


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(path: Path) -> str:
    value = json.loads(path.read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(first: float, second: float, message: str, tolerance: float = 1e-9) -> None:
    require(abs(first - second) <= tolerance, f"{message}: {first} != {second}")


def receipt(directory: Path) -> dict:
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    require(run["state"] == "complete", f"Incomplete run: {directory}")
    require(digest(directory / "report.json") == run["report_sha256"], f"Report digest differs: {directory}")
    require(digest(directory / "source.zip") == run["source_snapshot_sha256"], f"Source snapshot differs: {directory}")
    return json.loads((directory / "report.json").read_text(encoding="utf-8"))


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    tp, fn = np.sum((y == 1) & (p == 1)), np.sum((y == 1) & (p == 0))
    tn, fp = np.sum((y == 0) & (p == 0)), np.sum((y == 0) & (p == 1))
    return float((tp / (tp + fn) + tn / (tn + fp)) / 2)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    statistic = mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided").statistic
    return float(statistic / (np.sum(y == 1) * np.sum(y == 0)))


def above_chance_p(y: np.ndarray, p: np.ndarray) -> float:
    table = [[np.sum((y == 1) & (p == 1)), np.sum((y == 1) & (p == 0))],
             [np.sum((y == 0) & (p == 1)), np.sum((y == 0) & (p == 0))]]
    return float(fisher_exact(table, alternative="greater").pvalue)


def paired_p(y: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    a, b = first == y, second == y
    pos, neg = np.sum(y == 1), np.sum(y == 0)
    kp, kn = int(np.sum((a != b) & (y == 1))), int(np.sum((a != b) & (y == 0)))
    gain_p, gain_n = int(np.sum(a & ~b & (y == 1))), int(np.sum(a & ~b & (y == 0)))
    observed = (2 * gain_p - kp) / (2 * pos) + (2 * gain_n - kn) / (2 * neg)
    total, tied = 0.0, 0.0
    for xp in range(kp + 1):
        for xn in range(kn + 1):
            value = (2 * xp - kp) / (2 * pos) + (2 * xn - kn) / (2 * neg)
            mass = binom.pmf(xp, kp, 0.5) * binom.pmf(xn, kn, 0.5)
            if value >= observed - 1e-12:
                total += mass
            if abs(value - observed) <= 1e-12:
                tied += mass
    return float(observed), float(min(total - tied / 2, 1.0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/confirmation-v1.json"))
    parser.add_argument("--lock-dir", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, default=Path("data/cohort/confirmation-v1/connectivity.npz"))
    parser.add_argument("--development", type=Path, default=Path("data/cohort/v1-verified/connectivity.npz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inputs = {"audit_script": Path(__file__), "protocol": args.config, "lock_report": args.lock_dir / "report.json",
              "score_report": args.score_dir / "report.json", "predictions": args.score_dir / "predictions.csv",
              "confirmation": args.confirmation, "development": args.development}
    with recorded_run(args.output_dir, {"experiment": "confirmation-audit"}, inputs) as run:
        shutil.copy2(__file__, args.output_dir / "audit_script.py")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        lock, score = receipt(args.lock_dir), receipt(args.score_dir)
        build = receipt(args.confirmation.parent)
        protocol = canonical(args.config)
        for name, report in (("lock", lock), ("score", score), ("build", build)):
            require(report["protocol_canonical_sha256"] == protocol, f"{name} used a different protocol")
        require(score["lock_report_sha256"] == digest(args.lock_dir / "report.json"), "Score used a different lock report")
        require(score["confirmation_dataset_sha256"] == digest(args.confirmation), "Score used a different dataset")
        require(score["predictions_sha256"] == digest(args.score_dir / "predictions.csv"), "Predictions digest differs")
        require(lock["development_dataset_sha256"] == digest(args.development), "Lock used a different development dataset")
        with np.load(args.confirmation, allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        with np.load(args.development, allow_pickle=False) as arrays:
            require(not set(arrays["subject_ids"].tolist()) & set(data["subject_ids"].tolist()), "Development overlap")
        ids, y = data["subject_ids"], data["labels"]
        X = np.column_stack([data["age"], data["sex"], data["mean_fd"], data["features"]])
        with (args.score_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        declared = [m["name"] for m in config["models"]]
        require(sorted({r["model"] for r in rows}) == sorted(declared), "Prediction file models differ from the protocol")
        predictions = {}
        for name in declared:
            subset = [r for r in rows if r["model"] == name]
            require([int(r["subject_id"]) for r in subset] == ids.tolist(), f"Participant order differs: {name}")
            require([int(r["label"]) for r in subset] == y.tolist(), f"Labels differ: {name}")
            p = np.array([int(r["prediction"]) for r in subset])
            s = np.array([float(r["score"]) for r in subset])
            record = next(m for m in lock["models"] if m["name"] == name)
            path = args.lock_dir / "models" / record["model_file"]
            require(digest(path) == record["model_sha256"], f"Locked model changed: {name}")
            model = joblib.load(path)
            np.testing.assert_allclose(model.decision_function(X), s, rtol=0, atol=1e-9, err_msg=f"Scores differ: {name}")
            require(np.array_equal(model.predict(X), p), f"Predictions differ on re-run: {name}")
            summary = score["summaries"][name]
            close(balanced_accuracy(y, p), summary["balanced_accuracy"], f"BA differs: {name}")
            close(auroc(y, s), summary["auroc"], f"AUROC differs: {name}")
            close(above_chance_p(y, p), summary["above_chance_exact"]["one_sided_p"], f"Exact p differs: {name}")
            predictions[name] = p
        best = lock["best_classical"]
        candidates = {m["name"]: m["inner_balanced_accuracy"] for m in lock["models"] if m["name"] in best["candidates"]}
        require(best["name"] == max(candidates, key=lambda n: (candidates[n], -list(candidates).index(n))), "Best classical selection differs")
        hypotheses = []
        for hypothesis in score["hypotheses"]:
            if hypothesis["test"] == "above_chance_exact":
                close(above_chance_p(y, predictions[hypothesis["model"]]), hypothesis["result"]["one_sided_p"],
                      f"{hypothesis['id']} p differs")
            else:
                difference, p_value = paired_p(y, predictions[hypothesis["model"]], predictions[hypothesis["resolved_comparator"]])
                close(difference, hypothesis["result"]["difference"], f"{hypothesis['id']} difference differs")
                close(p_value, hypothesis["result"]["one_sided_mid_p"], f"{hypothesis['id']} mid-p differs", 1e-9)
            hypotheses.append({"id": hypothesis["id"], "outcome": hypothesis["outcome"], "tested": hypothesis["tested"]})
        result = {"audit": "passed", "subjects": int(len(y)), "models": len(declared), "prediction_rows": len(rows),
                  "hypotheses": hypotheses, "script_sha256": digest(Path(__file__)),
                  "scope": "Receipts, re-prediction from locked files, metrics and exact tests recomputed independently; "
                           "bootstrap intervals and shot-noise draws are not recomputed"}
        summary = {key: result[key] for key in ("audit", "subjects", "models", "prediction_rows", "hypotheses")}
        run.finish(result)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
