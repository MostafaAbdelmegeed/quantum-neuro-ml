# Confirmation results: locked models on held-out ABIDE I sites

Scored once on 2026-11-27 under the [frozen protocol](confirmation-protocol.md). Receipts: [lock](results/confirmation-lock.json), [dataset](results/confirmation-dataset.json), [result](results/confirmation-result.json), [independent audit](results/confirmation-audit.json).

## Short answer

The primary hypothesis was inconclusive. The locked full-edge logistic model reached 60.7% pooled balanced accuracy on 83 unseen participants (AUROC 0.694). Its exact one-sided p-value was 0.042, above the pre-specified 0.025, and its conservative 95% interval ran from 50.4% to 73.4%. The result sits in the range earlier ABIDE leave-site-out studies report, about 8 points below the development estimate.

Because H1 did not reach a positive outcome, the fixed sequence stopped and the quantum hypotheses were not tested. Descriptively, the 4-qubit kernel had the highest balanced accuracy of any locked model, at 65.6%. Three findings temper that number. The same circuit with its entangling gates removed, a classical product-of-cosines kernel, scored 64.0%. Finite-shot estimation of the kernel cut balanced accuracy to 60.4% at 10,000 shots and near chance at 100. Its AUROC (0.643) was also below the full-edge model's.

## What was frozen, and when

| Step | Commit or time | What it fixed |
|---|---|---|
| Protocol freeze | `1ffcae5` | Hypotheses, decision rules, models, grids, analysis and audit code |
| Citation corrections | `6c571b5` | Wording of literature claims only; configuration unchanged |
| Lock receipt | `53051fe` | 17 fitted models and their SHA-256 hashes, fitted on the 432 development participants |
| Dataset receipt | `72af853` | The validated confirmation set, built after the lock |
| Single scoring run | 2026-11-27 | Predictions and the pre-specified analysis |

The lock reproduced the pre-freeze dry run exactly, including every selected hyperparameter and inner-CV score. The audit loaded each locked model file, re-predicted all 1,411 prediction rows (17 models × 83 participants) and recomputed every balanced accuracy, AUROC and exact p-value with separate code. It passed. It does not recompute the bootstrap intervals or the shot-noise draws, and it copies the hypothesis outcomes from the score report instead of re-deriving them. Applying the H1 rule by hand to the published numbers gives the same outcome: p = 0.042 is above 0.025, and the interval's upper bound of 0.734 is above the 0.60 floor.

## Confirmation set

Of the 104 pool participants, 83 remained after the frozen scan rules (37 autism, 46 control, eight acquisition groups). All 18 OHSU scans have 78 timepoints, below the 100-timepoint minimum, so OHSU dropped out entirely. Three SDSU scans had a constant ROI signal. These rules were pre-specified, so the losses are not deviations, but the protocol's precision figures assumed 104 participants. At 37 and 46 per class, a balanced-accuracy interval near 0.60 is about ±10.6 points rather than ±9.

| Group | Autism | Control |
|---|---:|---:|
| KKI | 8 | 20 |
| SDSU | 7 | 13 |
| OLIN | 11 | 6 |
| PITT | 7 | 4 |
| MAX_MUN | 2 | 1 |
| CALTECH | 0 | 2 |
| SBL | 1 | 0 |
| STANFORD | 1 | 0 |

Mean age was 15.4 years (development 16.4), and the oldest participant was 56.2, beyond the development maximum of 50.2. Mean framewise displacement was 0.091 mm against 0.074 mm in development, so the confirmation scans move more on average while staying under the 0.2 mm cutoff.

## Pre-specified hypotheses

| Hypothesis | Estimate | Test | Outcome |
|---|---|---|---|
| H1: full-edge logistic BA > 0.5 | 0.607; conservative 95% interval 0.504 to 0.734 | exact one-sided p = 0.042 | inconclusive |
| H2: PCA4 quantum > matched PCA4 logistic | +0.098; 95% interval −0.008 to +0.206 | mid-p 0.039 | not tested (gate closed) |
| H3: PCA4 quantum > best classical (random forest) | +0.046; 95% interval −0.063 to +0.151 | mid-p 0.193 | not tested (gate closed) |

H1 met one of its two conditions: the conservative interval excluded 0.5. It missed the other, p < 0.025. At a one-sided 0.05 it would have passed. The protocol chose 0.025 before scoring, so the outcome stands as inconclusive. It did not fail either, because the interval's upper bound is well above the 0.60 floor. A within-site label permutation of the same predictions gave p = 0.040, so site-linked label structure does not explain the result.

Had H2 been tested, its mid-p of 0.039 would also have missed 0.025, giving "inconclusive (underpowered)". The Bayesian bootstrap puts a 0.90 posterior probability on the quantum-minus-logistic difference exceeding +3 points, and 0.61 for the difference against the random forest.

## All locked models

Pooled over the 83 participants. Intervals are class-stratified participant bootstraps; exact p tests balanced accuracy above 0.5.

| Model | Role | BA | 95% interval | AUROC | Sens. | Spec. | Exact p |
|---|---|---:|---|---:|---:|---:|---:|
| Full-edge logistic | primary | 0.607 | 0.504 to 0.713 | 0.694 | 0.65 | 0.57 | 0.042 |
| PCA4 quantum kernel | key secondary | 0.656 | 0.555 to 0.756 | 0.643 | 0.70 | 0.61 | 0.004 |
| PCA4 logistic | key secondary | 0.558 | 0.453 to 0.664 | 0.596 | 0.59 | 0.52 | 0.202 |
| PCA4 RBF SVM | key secondary | 0.547 | 0.442 to 0.656 | 0.603 | 0.59 | 0.50 | 0.262 |
| PCA4 product-state ablation | secondary | 0.640 | 0.537 to 0.742 | 0.630 | 0.65 | 0.63 | 0.010 |
| PCA4 random forest (best classical) | secondary | 0.610 | 0.507 to 0.713 | 0.616 | 0.57 | 0.65 | 0.037 |
| PCA4 Laplacian SVM | secondary | 0.545 | 0.439 to 0.653 | 0.583 | 0.57 | 0.52 | 0.278 |
| Residualized full-edge logistic | secondary | 0.610 | 0.504 to 0.715 | 0.682 | 0.57 | 0.65 | 0.037 |
| Residualized PCA4 quantum | secondary | 0.629 | 0.526 to 0.729 | 0.674 | 0.54 | 0.72 | 0.015 |
| Residualized PCA4 logistic | secondary | 0.596 | 0.493 to 0.702 | 0.663 | 0.54 | 0.65 | 0.062 |
| Covariates only (age, sex, motion) | control | 0.566 | 0.463 to 0.669 | 0.581 | 0.68 | 0.46 | 0.159 |

Only H1's p-value is confirmatory. The others are descriptive and uncorrected for multiplicity.

The PCA seed arms (137 and 2026) produced predictions identical to seed 42 for every model. Randomized PCA with five power iterations reached the same components on 432 participants regardless of seed, so those arms add no information. The protocol did not anticipate this.

## Development versus confirmation

Pooled balanced accuracy and AUROC; the development column is pooled out-of-fold predictions from nested leave-one-site-out evaluation.

| Model | Development BA / AUROC | Confirmation BA / AUROC |
|---|---|---|
| Full-edge logistic | 0.690 / 0.761 | 0.607 / 0.694 |
| PCA4 quantum kernel | 0.601 / 0.655 | 0.656 / 0.643 |
| PCA4 logistic | 0.581 / 0.610 | 0.558 / 0.596 |
| PCA4 RBF SVM | 0.571 / 0.614 | 0.547 / 0.603 |
| Residualized full-edge logistic | 0.653 / 0.699 | 0.610 / 0.682 |
| Covariates only | 0.581 / 0.653 | 0.566 / 0.581 |

The full-edge model lost about 8 points of balanced accuracy and 0.07 AUROC, close to the 0.08 AUROC drop a blinded autism challenge saw on a new site. The quantum kernel moved the other way. Its development pooled lead over matched logistic was +2.0 points. Here it is +9.8, with an interval that still includes zero. In the lock-time inner cross-validation on development data, the same kernel ranked last of the six raw PCA4 arms (0.578 against 0.586 to 0.615 for logistic, RBF, Laplacian, forest and the product-state ablation). With 83 participants and intervals about 20 points wide, the reversal is compatible with noise in either direction.

## What the controls show

Entanglement. The product-state ablation keeps the angle encoding and drops the IsingZZ gates, which makes its kernel a classical product of cosines. It trailed the full quantum kernel by 1.6 points (95% interval −4.3 to +8.1). Most of the kernel's performance on these sites does not need entanglement.

Shot noise. With the locked SVM unchanged and each test-kernel entry resampled from a binomial, balanced accuracy averaged 0.526 at 100 shots, 0.554 at 1,000 and 0.604 at 10,000. Even at 10,000 shots, 13% of predictions changed from the exact-kernel result. The descriptive edge over classical readouts exists only in exact statevector simulation.

Comparator set. The lock picked the random forest as the best classical PCA4 model by inner-CV score (0.615). It reached 0.610 here, 4.6 points behind the quantum kernel (mid-p 0.19). The matched logistic and RBF arms, the comparators behind the original development claim, scored 0.558 and 0.547, near the bottom of the PCA4 models with the Laplacian SVM (0.545).

Nuisance. Age, sex and motion alone gave 0.566 (p = 0.16), and residualizing the edges on those covariates left the full-edge result unchanged (0.610 against 0.607).

Gram diagnostics, computed at lock time on development data: the quantum kernel's mean off-diagonal value was 0.138 with an effective rank of 36, far from the 1/16 concentration floor. The selected RBF (γ = 0.025) was much smoother, with mean 0.74 and effective rank 2.9.

## Calibration

The full-edge model's calibration slope was 0.49 and its calibration-in-the-large −0.39 (Brier 0.235), so its probabilities are too extreme and slightly too high for autism on these sites. Class weighting during training contributes to the intercept by design. The PCA4 logistic model, fitted with the strongest regularization, produced probabilities so close to 0.5 that its slope (5.8) carries little meaning.

## Per site

Descriptive only. Three sites contain one diagnosis and four have three or fewer participants.

| Group | Full-edge logistic: autism / control correct | PCA4 quantum: autism / control correct |
|---|---|---|
| KKI (8 / 20) | 7 / 7 | 8 / 7 |
| SDSU (7 / 13) | 3 / 10 | 5 / 11 |
| OLIN (11 / 6) | 6 / 3 | 6 / 5 |
| PITT (7 / 4) | 4 / 4 | 3 / 3 |
| MAX_MUN (2 / 1) | 2 / 0 | 2 / 1 |
| CALTECH (0 / 2) | – / 2 | – / 1 |
| SBL (1 / 0) | 1 / – | 1 / – |
| STANFORD (1 / 0) | 1 / – | 1 / – |

Both models misclassified most KKI controls (13 of 20), which pulls specificity down. KKI is the largest group and, at a mean age of 10.1 years, the youngest of the groups with more than one participant, so this is worth a closer look in any follow-up.

## Deviations and surprises

There were no deviations from the analysis plan. Three things the protocol did not anticipate:

1. OHSU's 78-timepoint scans fell under the frozen minimum, removing a whole site and 18 participants.
2. The PCA seed sensitivity arms duplicated the seed-42 models exactly.
3. The PCA4 logistic calibration slope is not interpretable, because its probabilities barely move from 0.5.

## Review after scoring

A code review after the scoring run found six weaknesses in the v1 tooling. The code stays as it ran, so that it matches the published receipts, and none of the six changed a prediction or a metric in this run.

1. The audit copies the hypothesis outcomes instead of re-deriving them. The H1 rule is applied by hand in the section on what was frozen.
2. The best-classical rule uses a built-in list of model families instead of the configuration's list. The two lists are identical in v1.
3. Scoring does not check the hash of the development file. The local score receipt records the same development file hash as the lock receipt (`65e42433…`).
4. The confirmation covariates are not range-checked. All 83 are valid: age 8.2 to 56.2 years, sex codes 1 and 2, mean FD at most 0.199 mm.
5. Validation accepts some malformed hypothesis lists. The v1 list is well formed.
6. The lock counts convergence warnings but discards any other warnings, so this run cannot show whether one occurred.

SBL and STANFORD have one participant each, so their per-site rows show one person's model result. The protocol pre-specified per-site correct counts, ABIDE diagnoses are already public, and no participant IDs are published, so the rows stay. A v2 protocol should fix the six items above and suppress per-site results for groups with fewer than five participants.

## Interpretation

This test neither confirms nor refutes the connectivity signal. The locked model scored above chance, its interval excluded 0.5, and its 60.7% is in the range earlier studies report for unseen ABIDE sites. Its p-value missed the stricter threshold chosen in advance, so it cannot be called confirmed. The result is held-out evidence for the benchmark's main classical claim, and it falls short of the confirmation the protocol defined.

The quantum result should be read narrowly. A compressed 4-qubit kernel did best on these 83 participants, but the confirmatory test of that comparison never ran. The entanglement-free classical version came within 1.6 points, and the advantage over classical readouts disappears once the kernel is estimated from realistic shot counts. None of this is evidence of quantum advantage. The data are compatible with a small, mostly classical benefit from the cosine-shaped angle-encoding kernel on these features, and that is a question for a larger independent cohort with its own frozen protocol.

## Reproduce

```bash
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation lock --output-dir results/confirmation-lock-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation build --output-dir data/cohort/confirmation-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation score --lock-dir results/confirmation-lock-v1 --output-dir results/confirmation-score-v1
uv run --locked --extra quantum python scripts/audit_confirmation.py --lock-dir results/confirmation-lock-v1 --score-dir results/confirmation-score-v1 --output-dir results/confirmation-audit-v1
```

A rerun needs new output directories; every stage refuses to overwrite completed results. Downloading the scans needs network access and the [data-use terms](data-use.md).
