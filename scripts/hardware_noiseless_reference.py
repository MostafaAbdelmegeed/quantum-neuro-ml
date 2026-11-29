"""Noiseless-device AUROC and balanced accuracy at the hardware shot count.

Added after the hardware run. The frozen protocol promised AUROC beside the
noiseless-device distribution, but the frozen analysis code only simulated
balanced accuracy for that device. This script fills the gap with the same
procedure (binomial test-kernel entries at the run's shot count, no
correction) and reports where each hardware metric falls in that
distribution. It reads the frozen task, the confirmation diagnoses and the
completed analysis report, and changes none of them.

    uv run --locked --extra quantum python scripts/hardware_noiseless_reference.py \
        --task-dir results/hardware-task-v1 --analysis-dir results/hardware-analysis-v1 \
        --output docs/results/hardware-noiseless-reference.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quantum_neuro_ml import confirmation_stats as cstats
from quantum_neuro_ml.confirmation import load_confirmation_dataset
from quantum_neuro_ml.hardware import DEFAULT_CONFIG, load_config, load_task
from quantum_neuro_ml.provenance import digest, write_json

SEED = 20261201
REPLICATES = 10_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(DEFAULT_CONFIG)
    task, task_report = load_task(args.task_dir)
    report_path = args.analysis_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["task_sha256"] != task_report["task_sha256"]:
        raise ValueError("Analysis report belongs to a different task file")
    arrays, _ = load_confirmation_dataset(Path(config["source"]["confirmation_dataset"]),
                                          Path(config["source"]["confirmation_protocol"]))
    if not np.array_equal(arrays["subject_ids"], task["test_subject_ids"]):
        raise ValueError("Confirmation participants differ from the task file")
    labels = arrays["labels"]

    shots = int(report["shots"])
    rng = np.random.default_rng(SEED)
    exact, weights, intercept = task["exact_kernel"], task["weights"], float(task["intercept"])
    auroc, ba = [], []
    for start in range(0, REPLICATES, 50):
        count = min(50, REPLICATES - start)
        values = (rng.binomial(shots, exact, size=(count, *exact.shape)) / shots) @ weights + intercept
        auroc.extend(cstats.auroc(labels, v) for v in values)
        ba.extend(cstats.balanced_accuracy(labels, (v > 0).astype(int)) for v in values)
    auroc, ba = np.asarray(auroc), np.asarray(ba)

    def summary(x: np.ndarray) -> dict:
        return {"median": float(np.median(x)), "p2_5": float(np.percentile(x, 2.5)),
                "p97_5": float(np.percentile(x, 97.5))}

    hardware = {name: {"auroc": m["auroc"], "auroc_percentile": float(100 * np.mean(auroc <= m["auroc"])),
                       "balanced_accuracy": m["balanced_accuracy"],
                       "balanced_accuracy_percentile": float(100 * np.mean(ba <= m["balanced_accuracy"]))}
                for name, m in report["metrics"].items() if name != "exact"}
    write_json(args.output, {
        "purpose": "hardware_noiseless_reference_post_hoc", "shots": shots, "replicates": REPLICATES, "seed": SEED,
        "task_sha256": task_report["task_sha256"], "analysis_report_sha256": digest(report_path),
        "exact": report["metrics"]["exact"], "noiseless_device": {"auroc": summary(auroc), "balanced_accuracy": summary(ba)},
        "hardware": hardware,
    })


if __name__ == "__main__":
    main()
