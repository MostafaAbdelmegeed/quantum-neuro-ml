# Hardware protocol v1: the locked fidelity kernel on IBM Quantum

Status: frozen before any quantum time was used. The freeze commit is the first commit that contains this file together with [`config/hardware-v1.json`](../config/hardware-v1.json), [`src/quantum_neuro_ml/hardware.py`](../src/quantum_neuro_ml/hardware.py), [`src/quantum_neuro_ml/hardware_ibm.py`](../src/quantum_neuro_ml/hardware_ibm.py) and the separate Qiskit environment in [`hardware/`](../hardware). Every later receipt records the canonical SHA-256 of the configuration.

## Why this test exists

Every quantum result in this repository so far comes from exact statevector simulation. In the [confirmation study](confirmation-results.md), the locked 4-qubit kernel scored 65.6% balanced accuracy on 83 held-out participants. When each test-kernel entry was instead estimated from a finite number of measurements, it fell to 55.4% at 1,000 shots and 60.4% at 10,000. That analysis modelled sampling noise only. A real processor adds gate errors, readout errors and crosstalk on top.

This study measures the same kernel entries on an IBM Heron processor and scores the same locked SVM with them. It asks three questions:

1. Does the device noise act like a uniform fog that a cheap correction can remove?
2. How many of the 83 predictions move beyond what sampling noise alone would move?
3. What does a full run cost in quantum seconds, circuits and shots?

It is not a new test of the diagnosis claim. The 83 participants and their labels were already used once in the confirmation study, so balanced accuracy here is descriptive. The outcomes that carry decision rules compare hardware predictions with the exact-kernel predictions of the same model, and they never use a label.

## What is measured

The locked model is `raw_pca4_quantum_s42` (file SHA-256 `8dcb8bea…`), an SVM with C = 10 on a depth-1, 4-qubit fidelity kernel. It has 323 support vectors and an intercept of 0.095. Its decision function rebuilds exactly from the support-vector columns of the kernel (largest difference 3 × 10⁻¹³), so only the 83 × 323 = 26,809 test-by-support-vector entries are needed.

Each entry is a compute-uncompute circuit: the feature map for the test participant, a barrier, the inverse feature map for the support vector, then measurement. The probability of reading 0000 is the kernel value. The feature map applies H and RY(aᵢ) to every qubit, then RZZ(aᵢaᵢ₊₁/π) along a chain, which is the PennyLane circuit the model was trained with. On 200 entries the Qiskit circuit matches the stored exact kernel to 7.8 × 10⁻¹⁶, and an independent numpy implementation matches both.

A self circuit compares a point with itself, so its ideal value is exactly 1. The run includes one self circuit for every test participant and every support vector (406 in all). Leftover slots in the last circuit hold extra self circuits of randomly chosen points.

Each 4-qubit circuit uses a small part of a 156-qubit chip, so many run side by side. The run selects disjoint chains of four connected qubits, best calibration first, and never places two chains on neighbouring qubits. Slots are assigned to chains at random with a fixed seed, so a weak chain does not line up with particular participants. On the 29 November calibration of `ibm_kingston`, this gave 21 chains, 12 CZ gates per chain and 1,296 circuits for 27,216 slots.

The device is whichever of `ibm_kingston`, `ibm_fez` and `ibm_marrakesh` has the lowest median CZ error when the pilot runs. The sampler uses IBM's default repetition delay, with dynamical decoupling, gate twirling, measurement twirling and readout mitigation all off. The analysis therefore sees the device's raw behaviour, and only the corrections below are applied.

## Order of operations

1. Freeze: commit this protocol, the configuration, both modules and the hardware lockfile.
2. Prepare, in the main environment: verify the confirmation receipts and write a task file with angles, support-vector weights, the intercept and the exact kernel. The task file holds no diagnoses.
3. Pilot: two small jobs of self circuits only, 20 and 80 circuits at 500 shots, fit quantum seconds = overhead per job + rate × circuits × shots. Pilot counts never enter the analysis.
4. Main run: the shot count is the largest of 500, 1,000, 2,000 and 4,000 whose predicted time fits within both 420 seconds and the remaining allowance minus a 60-second reserve. At IBM's 250-microsecond repetition delay this should be 1,000 shots and about 330 seconds. If no option fits, nothing runs until the next 28-day window.
5. Analyze, in the main environment: compute the label-free outcomes first, then read the diagnoses for the descriptive metrics.
6. Export the receipts to `docs/results` and write the results note.

```bash
uv run --locked --extra quantum python -m quantum_neuro_ml.hardware prepare --output-dir results/hardware-task-v1
uv run --project hardware --locked python -m quantum_neuro_ml.hardware_ibm pilot --task-dir results/hardware-task-v1 --output-dir results/hardware-pilot-v1
uv run --project hardware --locked python -m quantum_neuro_ml.hardware_ibm run --task-dir results/hardware-task-v1 --pilot-dir results/hardware-pilot-v1 --output-dir results/hardware-run-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.hardware analyze --task-dir results/hardware-task-v1 --counts-dir results/hardware-run-v1 --output-dir results/hardware-analysis-v1
```

The run writes each job ID to a ledger before waiting for it. If the connection drops, rerunning the same command collects the submitted jobs instead of submitting them again. Each main job is capped at 1.5 times its predicted quantum time.

## Corrections

Hubregtsen et al. model device noise on an embedding kernel as depolarizing noise, which mixes the ideal value with the value of a fully random state: K_dev = Λ·K + (1 − Λ)/16 for four qubits [1]. Because a self circuit has K = 1, its measured value gives Λ. Four versions of the kernel are scored.

| Correction | Survival Λ used for each entry | Role |
|---|---|---|
| `block_mean` | the mean of the self circuits run on the same chain | primary |
| `global_mean` | the mean of all self circuits (their M-MEAN) | secondary |
| `split` | λᵢλⱼ, from each point's own self circuits (their M-SPLIT) | secondary |
| `none` | raw zero-outcome frequencies | secondary |

A uniform correction cannot change this model's predictions much, and the reason is worth stating. An SVM's support-vector weights sum to zero, so under uniform fog every decision value becomes f_fog − b = Λ(f − b). Only the intercept can turn a shrunken score into a different prediction. With b = 0.095 against a median |f| of 0.71, uniform fog changes almost nothing. What can change predictions is noise that differs between chains, or noise that is not fog at all. A unit test checks the identity.

## Outcomes and decision rules

Q1, kernel level. R is the squared error of the `block_mean` entries against the exact kernel, divided by the variance that fog and binomial shots alone would produce at the measured Λ. The 95% interval comes from resampling the 83 test participants 2,000 times.

| Q1 outcome | Rule |
|---|---|
| consistent with fog and shots | upper bound of R at most 1.25 |
| noise beyond fog | lower bound of R above 1.25 |
| unclear | anything else |

The 1.25 margin is our choice: it allows non-fog error up to a quarter of the fog-and-shot variance. In simulations of a pure-fog device, R is 1.00 (95% range 0.98 to 1.03).

Q2, decision level. Count how many of the 83 `block_mean` predictions differ from the exact-kernel predictions. The reference is 2,000 simulated devices whose only errors are chain-level fog at the measured Λ plus binomial shots. Each simulated device re-estimates its own Λ from its own self circuits and applies the same correction. If the count is above the reference's 97.5th percentile, the outcome is "noise beyond fog changes decisions". Otherwise the outcome is "decisions consistent with fog and shots". A count below the 2.5th percentile of a noiseless device at the same shots is flagged as a sign of a data-handling error.

Q3, cost, descriptive only:

- prediction changes without correction, against 10,000 simulated noiseless devices at the same shot count;
- quantum seconds, jobs, circuits and shots;
- balanced accuracy and AUROC for every correction, beside the exact kernel (65.6%, 0.643) and the noiseless-device distribution;
- per-chain fits of raw against exact kernel values. These are diagnostics only, because they use the exact kernel.

## Predictions from the dry run

Before freezing, the whole pipeline ran on local simulators. The packed 21-chain circuit was checked noiselessly against the exact kernel (largest z-score 2.7). Then every slot was simulated with the noise model Qiskit Aer builds from the device's calibration, one chain at a time with a density matrix. The simulation includes gate errors, relaxation and readout errors. It leaves out crosstalk between chains and drift during the run.

| Quantity, 1,000 shots | Dry-run value |
|---|---|
| Chain survival Λ | 0.86 to 0.95, mean 0.93 |
| R for `block_mean` (Q1) | 1.28, interval 1.24 to 1.31: unclear |
| Prediction changes, `none` / `block_mean` / `global_mean` / `split` | 32 / 25 / 32 / 32 |
| Fog-and-shots reference (Q2) | median 25, 95% range 18 to 33: consistent |
| Noiseless device at the same shots | median 24, 95% range 17 to 32 |
| Kernel RMSE, `none` / `block_mean` | 0.017 / 0.011 |
| Balanced accuracy, `none` / `block_mean` | 60.4% / 57.4% |
| Balanced accuracy, noiseless device at 1,000 shots | 46.6% to 65.6% (95% range) |

The real device should do worse than this simulation, because crosstalk, drift and leakage are missing from it. The prediction is therefore R above 1.28 and a Q1 outcome of "noise beyond fog" or "unclear". For Q2, the prediction is that the corrected count stays near the reference, since the sampling noise at 1,000 shots moves about 24 predictions by itself.

The dry run also shows why balanced accuracy is not the measure of success here. The block correction moved predictions closer to the exact model (32 changes down to 25), yet balanced accuracy fell from 60.4% to 57.4%. On 83 participants, sampling noise alone spreads balanced accuracy across 19 points.

## Budget

The Open Plan allows 600 quantum seconds per rolling 28 days, and none had been used at freeze. The expected spend is 15 to 30 seconds for the pilot and about 330 seconds for the main run, leaving more than the 60-second reserve.

## Deviations

Any departure from this protocol will be listed in the results note with its reason. If IBM fails a job, the completed jobs are kept and the failed one is resubmitted once, and both facts are recorded. A run that produced counts is never repeated to obtain different numbers.

## Interpretation limits

This is one device on one day under one calibration, at a shot count set by a free allowance. It measures how device noise affects one locked 4-qubit kernel. It says nothing new about autism classification, and nothing about quantum advantage: a 4-qubit kernel is cheap to compute exactly on a laptop. Readout mitigation and twirling were left out on purpose so that the raw device behaviour is visible. A later version could add them and compare.

## References

1. Hubregtsen T, Wierichs D, Gil-Fuster E, Derks P-JHS, Faehrmann PK, Meyer JJ. Training quantum embedding kernels on near-term quantum computers. Phys Rev A 2022;106:042431. arXiv:2105.02276 (v1 full text read; Eqs. 29 and 37 to 39 define the noise model and the M-MEAN and M-SPLIT corrections).
2. Gentinetta G, Thomsen A, Sutter D, Woerner S. The complexity of quantum support vector machines. Quantum 2024;8:1225. On how finite-shot kernel estimation drives the cost of training and evaluation.
3. Miroszewski A, Fellous Asiani M, Mielczarek J, Le Saux B, Nalepa J. In search of quantum advantage: estimating the number of shots in quantum kernel methods. arXiv:2407.15776, 2024 (abstract read). Rules and heuristics for the number of circuit runs a kernel needs.
