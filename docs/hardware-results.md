# Hardware results: the locked fidelity kernel on IBM Quantum

Run once on 2026-11-29 on `ibm_kingston` under the [frozen protocol](hardware-protocol.md). Receipts: [task](results/hardware-task.json), [pilot](results/hardware-pilot.json), [run](results/hardware-run.json) and [analysis](results/hardware-analysis.json), plus a [noiseless-device reference](results/hardware-noiseless-reference.json) computed after the analysis.

## Short answer

The device noise is not a uniform fog. After the per-chain correction, the kernel entries carried 4.3 times the squared error that fog and 1,000-shot sampling would produce (95% interval 4.1 to 4.5, against a pre-set margin of 1.25). That error did not reach the predictions. The corrected kernel left 22 of the 83 predictions different from the exact kernel's, inside the 18 to 34 that a fog-only device gives and the 17 to 32 that sampling alone gives on a noiseless device.

The run used 390 of the 600 free quantum seconds, 372 of them for the 26,809 kernel entries. Balanced accuracy fell from 65.6% with the exact kernel to between 48.5% and 51.2%, and AUROC from 0.643 to about 0.50. These two metrics are descriptive, because the same 83 participants were already scored in the confirmation study.

## What was frozen, and when

| Step | Commit or time (UTC) | What it fixed |
|---|---|---|
| Protocol freeze | `562e888` | Questions, decision rules, corrections, shot rule, code and the Qiskit lockfile |
| Task file | `4ecf201` | Angles, support-vector weights, intercept and exact kernel of the locked model, with no diagnoses |
| Timing pilot | `23e46e1`, jobs at 14:47 | Seconds per job and per circuit-shot, and the 20 chains |
| Main run | `e43f7f3`, jobs from 14:49 to 14:57 | The SHA-256 of every slot count, before any diagnosis was read |
| Analysis | this commit, run at 14:57 | The pre-specified outcomes and the descriptive metrics |

Each commit was pushed to GitHub before the next stage started.

## Run

The pilot picked `ibm_kingston`, which had the lowest median CZ error of the three candidates (0.0018, against 0.0025 for `ibm_fez` and `ibm_marrakesh`). Its 14:26 calibration gave 20 chains that met the thresholds, one fewer than the morning calibration the dry run used, so the run needed 1,361 circuits instead of 1,296. Every chain had 12 CZ gates, which the transpiler check confirmed.

The two pilot jobs took 5 and 13 quantum seconds. The fit gave 2.33 seconds per job plus 0.267 milliseconds per circuit-shot. At that rate 1,000 shots needed a predicted 377 seconds, under the 420-second cap, while 2,000 would have needed 740. The six main jobs used 372 seconds. IBM reports job usage under `qpu_charge_time_seconds`, not the key the code reads first, so the code used its fallback, `job.usage()`, which returned the same values.

## Pre-specified outcomes

| Question | Result | Rule | Outcome |
|---|---|---|---|
| Q1, kernel level | R = 4.31, interval 4.10 to 4.51 | lower bound above 1.25 | noise beyond fog |
| Q2, decision level | 22 changes with `block_mean` | more than 34, the fog reference's 97.5th percentile | decisions consistent with fog and shots |
| Data-path check | 22 changes | fewer than 17, the noiseless device's 2.5th percentile | not flagged |

## Kernel level

Chain survival from the self circuits ranged from 0.82 to 0.94 (mean 0.90), a little below the dry run's 0.86 to 0.95. The weakest single point had a survival of 0.61. After the `block_mean` correction, the kernel's RMSE against the exact kernel was 0.021, about twice the dry run's 0.011.

The per-chain fits of raw against exact values show where the extra error comes from. Under fog, a chain with slope a reads 0000 with probability (1 − a)/16 when the exact kernel is 0. The 20 chains had an average intercept of 0.0107, about twice the 0.0054 their slopes imply, and every chain was above its fog value. The correction assumes the fog floor, so it keeps that excess and scales it up: corrected entries came out 0.0075 too high on average, against 0.0021 in the dry run. Relaxation during the circuit and readout errors that turn a 1 into a 0 both push probability toward 0000, which a depolarizing model does not describe. This run cannot separate the two.

The dry run's calibration-based noise model captured less than a tenth of this excess: R minus 1 was 0.28 in simulation and 3.31 on the device.

## Decision level

The extra kernel error left the predictions where sampling noise alone would leave them. With `block_mean`, 22 predictions differed from the exact kernel's. A simulated fog-only device at the measured survival gave a median of 26 (95% range 18 to 34), and a noiseless device at 1,000 shots gave 24 (17 to 32). The raw frequencies changed 29 predictions, `global_mean` 30 and `split` 23. The global correction differed from the raw kernel by one prediction, which is the intercept effect the protocol describes.

One explanation fits these numbers, though this run did not test it. The support-vector weights sum to zero, so an error shared by every entry cancels out of the decision value, and a floor that varies only slightly between chains almost cancels. Sampling noise is independent from entry to entry and does not cancel.

## Descriptive metrics

| Kernel | Prediction changes | Balanced accuracy | AUROC |
|---|---:|---:|---:|
| Exact | 0 | 65.6% | 0.643 |
| Raw (`none`) | 29 | 49.9% | 0.501 |
| `block_mean` (primary) | 22 | 51.2% | 0.484 |
| `global_mean` | 30 | 48.5% | 0.501 |
| `split` | 23 | 50.4% | 0.506 |
| Noiseless device at 1,000 shots, median (95% range) | 24 (17 to 32) | 56.1% (46.6% to 65.3%) | 0.589 (0.486 to 0.689) |

The noiseless-device AUROC comes from the post-hoc script described under deviations. Every hardware balanced accuracy is inside the noiseless device's 95% range, between its 5th and 14th percentiles. AUROC sits lower in its distribution, between the 2nd and 5th percentiles, and the `block_mean` value of 0.484 is just below the range. That suggests the device removed a little more of the ranking than sampling alone would, but it rests on one run of 83 participants, and AUROC carried no decision rule. The larger loss comes from the shot count: a noiseless device at 1,000 shots already gives up about 10 points of balanced accuracy at the median.

## Against the dry-run predictions

| Quantity, 1,000 shots | Dry run (frozen) | Hardware |
|---|---|---|
| Chain survival Λ | 0.86 to 0.95, mean 0.93 | 0.82 to 0.94, mean 0.90 |
| R for `block_mean` | 1.28 (1.24 to 1.31) | 4.31 (4.10 to 4.51) |
| Q1 outcome | unclear | noise beyond fog |
| Prediction changes, `none` / `block_mean` / `global_mean` / `split` | 32 / 25 / 32 / 32 | 29 / 22 / 30 / 23 |
| Fog-and-shots reference (Q2) | median 25 (18 to 33) | median 26 (18 to 34) |
| Kernel RMSE, `none` / `block_mean` | 0.017 / 0.011 | 0.024 / 0.021 |
| Balanced accuracy, `none` / `block_mean` | 60.4% / 57.4% | 49.9% / 51.2% |

The protocol predicted an R above 1.28 with a Q1 outcome of "noise beyond fog" or "unclear", and a corrected prediction count near the fog reference. Both held. The size of the kernel-level gap was larger than expected.

## Cost

Scoring 83 participants against 323 support vectors took 1,361 circuits, 1.36 million shots and 372 quantum seconds, about 14 milliseconds of device time per kernel entry and 4.5 seconds per participant. In the confirmation study's simulation, balanced accuracy recovered to 60.4% at 10,000 shots. At the pilot's rate, 10,000 shots would take about 3,640 seconds, which is six 28-day windows of the free plan. The exact kernel for the same entries takes seconds on a laptop.

## Deviations

1. The protocol promised AUROC beside the noiseless-device distribution, but the frozen analysis code simulated that device for balanced accuracy only. After the analysis, [`scripts/hardware_noiseless_reference.py`](../scripts/hardware_noiseless_reference.py) ran the same simulation (10,000 replicates, seed 20261201) and recorded AUROC as well. Its receipt names the analysis report it read. It changes no pre-specified outcome.
2. The protocol text cites 21 chains and 1,296 circuits from the morning calibration. The afternoon calibration gave 20 chains and 1,361 circuits. The protocol fixes the selection rule, not the count, so this follows the protocol, but the numbers differ from the text.

No job failed and nothing was resubmitted.

## Interpretation

On one device and one afternoon, IBM Heron noise on this 4-qubit kernel did not behave like depolarizing fog. It added probability to the all-zero outcome beyond what fog predicts, and the self-circuit corrections of Hubregtsen et al. kept that excess. At 1,000 shots, sampling noise was still the larger problem for this model. A noiseless device at the same shot count changes as many predictions as the real one did, and the free allowance does not reach the shot counts at which the kernel recovers its accuracy.

A follow-up could add a second calibration point per chain, such as circuits whose ideal probability of 0000 is zero, and fit the floor directly, together with the readout mitigation this protocol left out on purpose. That would need its own frozen protocol and fits in the remaining 210 seconds only at a lower shot count. The result says nothing new about autism classification and nothing about quantum advantage.

## Reproduce

```bash
uv run --locked --extra quantum python -m quantum_neuro_ml.hardware prepare --output-dir results/hardware-task-v1
uv run --project hardware --locked python -m quantum_neuro_ml.hardware_ibm pilot --task-dir results/hardware-task-v1 --output-dir results/hardware-pilot-v1
uv run --project hardware --locked python -m quantum_neuro_ml.hardware_ibm run --task-dir results/hardware-task-v1 --pilot-dir results/hardware-pilot-v1 --output-dir results/hardware-run-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.hardware analyze --task-dir results/hardware-task-v1 --counts-dir results/hardware-run-v1 --output-dir results/hardware-analysis-v1
uv run --locked --extra quantum python scripts/hardware_noiseless_reference.py --task-dir results/hardware-task-v1 --analysis-dir results/hardware-analysis-v1 --output docs/results/hardware-noiseless-reference.json
```

The pilot and run stages need an IBM Quantum account and spend quantum time, and a new run measures new counts. The analysis can be repeated on the published run only by someone who holds the local counts and the confirmation scans. Every stage refuses to overwrite a completed result.
