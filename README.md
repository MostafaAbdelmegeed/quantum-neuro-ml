<div align="center">

# Quantum Neuro ML

Classical and quantum machine learning on brain connectivity, tested on unseen sites and on IBM Quantum hardware

[![Tests](https://github.com/MostafaAbdelmegeed/quantum-neuro-ml/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MostafaAbdelmegeed/quantum-neuro-ml/actions/workflows/tests.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![PennyLane 0.45](https://img.shields.io/badge/PennyLane-0.45-6A1B9A)](https://pennylane.ai/)
[![Qiskit 2.6](https://img.shields.io/badge/Qiskit-2.6-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![IBM Quantum](https://img.shields.io/badge/IBM%20Quantum-ibm__kingston-0F62FE)](docs/hardware-results.md)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Benchmark results](docs/overnight-results.md) · [Held-out confirmation](docs/confirmation-results.md) · [IBM Quantum run](docs/hardware-results.md) · [Reproduction guide](docs/reproduction.md) · [Documentation](docs/README.md)

</div>

This repository asks whether quantum feature maps and trainable quantum readouts classify autism from resting-state fMRI connectivity better than matched classical models when the test data come from an acquisition site the model has never seen. It answers in three stages, each with a protocol committed before the data or the quantum time it used: a cross-site benchmark on 432 ABIDE I participants, a locked confirmation on 83 participants from held-out sites, and a run of the locked quantum kernel on a 156-qubit IBM Heron processor.

The short version is that a 4-qubit quantum kernel competes with classical models on compressed inputs, but the evidence does not show a quantum advantage. Its classical twin without entangling gates scores within 1.6 points, and the shot noise of a real device removes most of its lead.

## Results at a glance

| Stage | Question | Result |
|---|---|---|
| [Cross-site benchmark](docs/overnight-results.md) | Do quantum models help on an unseen acquisition group? | The PCA4 quantum kernel reached 64.6% balanced accuracy, above matched logistic (59.6%) and RBF (58.9%) models. The full-connectivity logistic model stayed best at 69.1%. |
| [Held-out confirmation](docs/confirmation-results.md) | Do the locked models hold on new sites? | The primary model scored 60.7% (p = 0.042 against a pre-set 0.025), so the confirmation was inconclusive. The quantum kernel scored 65.6% and its entanglement-free version 64.0%. |
| [IBM Quantum hardware](docs/hardware-results.md) | What does a real device do to the locked kernel? | The noise was not the depolarizing fog that standard corrections assume (R = 4.31 against a margin of 1.25), yet predictions moved no more than 1,000-shot sampling alone moves them. |

## Study design

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320, "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart LR
    subgraph S1["1. Cross-site benchmark"]
        direction TB
        A["ABIDE I, PCP C-PAC, CC200 atlas<br/>432 participants, 7 acquisition groups"] --> B["Matched representations<br/>full edges, PCA, graph, edge groups"]
        B --> C["Classical and quantum models<br/>leave one acquisition group out"]
    end
    subgraph S2["2. Held-out confirmation"]
        direction TB
        D["17 models locked<br/>on the development cohort"] --> E["Scored once on 83 participants<br/>from held-out sites"]
    end
    subgraph S3["3. Hardware run"]
        direction TB
        F["Locked 4-qubit kernel<br/>26,809 kernel entries"] --> G["ibm_kingston, 20 parallel chains<br/>1,000 shots, 372 quantum seconds"]
    end
    S1 -- "protocol frozen" --> S2
    S2 -- "protocol frozen" --> S3
```

Every fitted step, including scaling, residualization, PCA, graph encoding and edge grouping, uses only the training partition of its fold. Three grouped inner folds select hyperparameters before the final fit, and classical and quantum models see the same inputs, folds and dimensions.

<details>
<summary>Nested evaluation, step by step</summary>

![Nested evaluation: hold out one acquisition group, select hyperparameters in grouped inner folds, refit on the outer training groups, then evaluate on the untouched group. Repeat for all seven groups.](docs/figures/evaluation-flow.svg)

The cohort uses the ABIDE I PCP C-PAC filtered, no-global-signal-regression, CC200 derivatives. The frozen policy requires complete demographic and motion fields, five manual quality ratings marked OK, mean framewise displacement below 0.2 mm, at least 100 timepoints and a minimum group size. See the [cohort policy](docs/cohort-policy.md) and [cohort audit](docs/cohort-audit.md).

</details>

## 1. Cross-site benchmark

The quantum model is a fidelity kernel, $k(x, y) = |\langle 0 | U^\dagger(y) U(x) | 0 \rangle|^2$, where $U(x)$ encodes four PCA coordinates of a participant's connectivity as rotation angles on four qubits. It reached 64.6% mean site balanced accuracy over three PCA seeds, the best of the compressed models, while the logistic model on all connectivity edges reached 69.1%.

![Matched classical and quantum kernels on four, six and eight PCA coordinates. The four-coordinate raw quantum kernel is strongest within that compressed comparison; the result changes with dimension and nuisance handling.](docs/figures/pca-comparison.png)

<sub>Unweighted means across seven held-out acquisition groups for PCA seed 42. Error bars are descriptive 95% site-bootstrap intervals; outer training sets overlap.</sub>

| Model | Mean site balanced accuracy | Context |
|---|---:|---|
| Full-edge logistic reference | 69.1% | Complete connectivity representation |
| Raw PCA4 quantum kernel | 64.6% | Mean over three PCA seeds |
| Matched raw PCA4 logistic | 59.6% | Same compressed inputs and folds |
| Matched raw PCA4 RBF SVM | 58.9% | Same compressed inputs and folds |
| Raw PCA4 trainable quantum readout | 56.5% | Below its matched 19-parameter MLP at 58.8% |
| Raw edge co-variation, 16 groups, logistic | 65.3% | Exploratory representation follow-up |

The quantum kernel's lead within the compressed comparison weakened after nuisance residualization and with less training data, and it did not carry over to trainable quantum readouts. The [results report](docs/overnight-results.md) gives the paired differences, seed and permutation checks, and the weaker results.

<details>
<summary>Higher-order representation: groups of co-varying edges</summary>

The edge co-variation follow-up groups connectivity edges by how their strengths vary together across training participants, without using diagnoses to form the groups. The 16-group logistic model reached 65.3%, and the four-group quantum kernels were near chance. Signed group overlap across outer folds averaged only 30% to 42%, so the groups are cohort-dependent statistical summaries rather than stable brain modules.

![Classification using four, eight and sixteen groups of co-varying connectivity edges, with classical and quantum readouts.](docs/figures/edge-covariation-modules.png)

</details>

## 2. Held-out confirmation

Cohort v1 left 104 ABIDE I participants unused who passed every quality rule and were excluded only because their acquisition groups were small. Seventeen models were locked on the development cohort and scored once on the 83 who passed the frozen scan rules. The [protocol](docs/confirmation-protocol.md) was committed before any of those scans were downloaded.

| Locked model | Held-out balanced accuracy (83) | Development |
|---|---:|---:|
| Full-edge logistic (primary) | 60.7% | 69.0% |
| Raw PCA4 quantum kernel | 65.6% | 60.1% |
| Same circuit without entangling gates | 64.0% | not run |
| Raw PCA4 random forest, best classical by inner CV | 61.0% | not run |
| Matched raw PCA4 logistic | 55.8% | 58.1% |

The primary hypothesis was inconclusive: the exact one-sided p-value was 0.042 against a pre-set 0.025, with a conservative 95% interval of 50.4% to 73.4%. The fixed testing sequence therefore stopped before the quantum comparisons. An independent audit re-predicted all 1,411 rows from the locked model files and passed. The [results note](docs/confirmation-results.md) reports every arm and the controls.

## 3. IBM Quantum hardware run

The locked kernel was then measured on `ibm_kingston` for all 26,809 test-by-support-vector entries its SVM needs. Each entry is a compute-uncompute circuit, and the probability of reading 0000 is the kernel value.

![The 4-qubit compute-uncompute circuit: Hadamard and RY(x) on each qubit, ZZ rotations along the chain, a barrier, the inverse map for the second participant, then measurement.](docs/figures/kernel-circuit.png)

<sub>One kernel entry, with φ₀₁ = x₀x₁/π for the first participant, ψ₀₁ = y₀y₁/π for the second, and likewise along the chain. Twenty such circuits ran side by side on disjoint qubit chains of the 156-qubit chip.</sub>

Standard corrections treat device noise as depolarizing fog, $K_\text{dev} = \Lambda K + (1 - \Lambda)/16$, and estimate the survival $\Lambda$ from circuits that compare a point with itself. The [protocol](docs/hardware-protocol.md), a simulator dry run with predicted outcomes, and the timing pilot were each pushed before the next stage used quantum time.

![Kernel level: error ratio R of 1.00 for simulated pure fog, 1.28 for the dry run and 4.31 on ibm_kingston, against a margin of 1.25. Decision level: 22 corrected and 29 raw prediction changes, inside the 17 to 32 range of a noiseless device at 1,000 shots.](docs/figures/hardware-noise.png)

- The device added 4.3 times the kernel error that fog and sampling predict, mostly as extra probability on the all-zero outcome. All 20 chains showed this excess.
- Predictions barely felt it. The corrected kernel changed 22 of 83 predictions, inside the 17 to 32 that sampling alone changes on a noiseless device at 1,000 shots.
- The main run used 372 of the 600 quantum seconds the free plan allows per 28 days. At the measured rate, the 10,000 shots at which the kernel recovers its accuracy in simulation would take about 3,640 seconds.

## Safeguards

- The outer loop holds out whole acquisition groups, and no transform sees test data.
- Every quantum model has classical comparators on the same inputs, folds and dimension, including the same circuit with its entangling gates removed.
- The confirmation and hardware studies each fixed hypotheses, decision rules and code in a commit before any outcome existed. Deviations are listed in the results notes.
- Every run records SHA-256 hashes of its configuration, source snapshot, inputs, lockfiles and outputs, and later stages refuse inputs whose hashes differ.
- Separate code recomputed 161 benchmark settings and 69,552 held-out prediction rows, and re-predicted the 1,411 confirmation rows from the locked files.

## Quick start

Python 3.11 and [uv](https://docs.astral.sh/uv/) are required. The test suite runs offline and needs no data.

```bash
git clone https://github.com/MostafaAbdelmegeed/quantum-neuro-ml.git
cd quantum-neuro-ml
uv sync --locked --extra dev --extra graph --extra quantum --python 3.11
uv run --locked --extra dev --extra graph --extra quantum python -m pytest
```

To build the screened dataset and run the classical reference:

```bash
uv run --locked qneuro-abide-manifest --output data/manifests/abide-cpac-filt-noglobal-cc200.csv
uv run --locked qneuro-abide-cohort
uv run --locked qneuro-abide-build --workers 4
uv run --locked qneuro-abide-baseline
```

Downloading the derivatives needs network access and acceptance of the [ABIDE data-use terms](docs/data-use.md). The [reproduction guide](docs/reproduction.md) covers the quantum comparisons, audits and figures. The hardware stages use a separate Qiskit environment in [`hardware/`](hardware/) and an IBM Quantum account; their commands are in the [hardware protocol](docs/hardware-protocol.md).

## Repository layout

```text
quantum-neuro-ml/
├── src/quantum_neuro_ml/   data pipeline, representations, models, confirmation and hardware stages
├── config/                 frozen cohort, experiment and protocol configurations
├── scripts/                follow-up experiments, audits and figure generation
├── tests/                  fold isolation, numerical, receipt and circuit tests
├── hardware/               separate Qiskit environment for the IBM Quantum stages
├── docs/                   protocols, results notes, figures and public receipts
└── research/               literature review behind the confirmation protocol
```

`data/`, `results/` and `artifacts/` are local and ignored by Git. Scans, participant metadata and individual predictions are never committed; the public receipts in [`docs/results/`](docs/results/) hold aggregates only.

## Documentation

| Topic | Documents |
|---|---|
| Benchmark | [Research protocol](docs/research-protocol.md), [results report](docs/overnight-results.md), [sanitized aggregate](docs/results/aggregate.json) |
| Confirmation | [Frozen protocol](docs/confirmation-protocol.md), [results](docs/confirmation-results.md), [literature review](research/2026-11-27-confirmation-study/report.md) |
| Hardware | [Frozen protocol](docs/hardware-protocol.md), [results](docs/hardware-results.md) |
| Data | [Data card](docs/data-card.md), [cohort policy](docs/cohort-policy.md), [data use and citations](docs/data-use.md) |
| History | [Project log](docs/project-log.md), [full documentation index](docs/README.md) |

## Citation

Cite the repository with the commit you used, and cite the datasets listed in [data use](docs/data-use.md). The "Cite this repository" button on GitHub reads [`CITATION.cff`](CITATION.cff).

```bibtex
@software{abdelmegeed_quantum_neuro_ml_2026,
  author = {Abdelmegeed, Mostafa},
  title  = {Quantum Neuro ML: a cross-site classical and quantum connectivity benchmark},
  year   = {2026},
  url    = {https://github.com/MostafaAbdelmegeed/quantum-neuro-ml}
}
```

## License and related work

Code is released under [Apache-2.0](LICENSE). The ABIDE data are not redistributed and remain under their own terms.

The companion project, [Quantum generative learning](https://github.com/MostafaAbdelmegeed/quantum-generative-learning), studies classical training of IQP generators and Qiskit sampling on synthetic data.
