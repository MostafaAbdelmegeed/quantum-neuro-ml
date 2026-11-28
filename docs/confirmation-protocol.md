# Confirmation protocol v1: locked models on held-out ABIDE I sites

Status: frozen before the confirmation data were built or any confirmation label was read. The freeze commit is the first commit that contains this file together with [`config/confirmation-v1.json`](../config/confirmation-v1.json), [`src/quantum_neuro_ml/confirmation.py`](../src/quantum_neuro_ml/confirmation.py), [`src/quantum_neuro_ml/confirmation_stats.py`](../src/quantum_neuro_ml/confirmation_stats.py) and [`scripts/audit_confirmation.py`](../scripts/audit_confirmation.py). Every later artifact records the canonical SHA-256 of the configuration, so a changed protocol cannot pass silently.

The literature behind each decision is in the [research report](../research/2026-11-27-confirmation-study/report.md). Bracketed numbers below refer to its source list.

## Why this test exists

The benchmark's open problem is confirmation. Every result so far comes from nested leave-one-site-out evaluation on the same 432 participants, and the main quantum result (a 4-qubit fidelity kernel on four PCA coordinates) was the best of several compressed settings tried. ABIDE II cannot serve as an independent test yet because its public tables lack the motion and manual-QC fields the cohort policy requires ([readiness note](external-validation-readiness.md)).

Cohort v1 also left 104 ABIDE I participants unused. They passed every quality rule (derivative available, complete covariates, mean FD below 0.2 mm, all five manual ratings OK), and the policy excluded them only because their acquisition groups had fewer than 20 participants or fewer than 10 per diagnosis. No model, transform or hyperparameter search has ever used them. They come from the same PCP C-PAC `filt_noglobal` CC200 derivatives as the development cohort.

## What kind of evidence this is

Under the PROBAST+AI definition this is external validation: performance on "participant data that were not used for development" [2]. The sites, consortium, pipeline and QC rules match the development data, so in Steyerberg and Harrell's terms the test speaks to reproducibility more than to transportability [4]. Reports will call it "external evaluation on held-out ABIDE I sites (same consortium and pipeline)" and will not call it independent or geographic validation.

## Confirmation set

The pool is every ABIDE I participant whose only cohort-v1 exclusion reason is `site_below_minimum`. The rule, metadata fingerprint and expected counts are frozen in the configuration, and the build refuses to run if the pool differs.

| Acquisition group | Autism | Control | Total |
|---|---:|---:|---:|
| KKI | 8 | 20 | 28 |
| SDSU | 8 | 15 | 23 |
| OHSU | 11 | 7 | 18 |
| OLIN | 11 | 6 | 17 |
| PITT | 7 | 4 | 11 |
| MAX_MUN | 2 | 1 | 3 |
| CALTECH | 0 | 2 | 2 |
| SBL | 1 | 0 | 1 |
| STANFORD | 1 | 0 | 1 |
| Total | 49 | 55 | 104 |

Scan validation uses the development rules: participants are dropped for a constant or non-finite ROI signal or fewer than 100 timepoints. There is no site-size rule. Any exclusion is reported with its reason.

Case mix differs from development in ways the report must show (TRIPOD+AI item 16 [1]). Metadata, read before freezing, give these figures:

| | Development (432) | Confirmation pool (104) |
|---|---|---|
| Age, years (min / mean / max) | 6.5 / 16.4 / 50.2 | 8.2 / 14.7 / 56.2 |
| Mean FD, mm (mean) | 0.074 | 0.086 |
| Sex code 2 | 79 (18%) | 20 (19%) |
| Autism share | 47% | 47% |

Two disclosures. The oldest confirmation participants are older than anyone in development. One pool participant (50004, PITT) was among the eight scans in the October 2026 smoke test, which computed connectivity to check the download path and fitted nothing.

## Order of operations

1. Freeze: commit this protocol, the configuration, the scoring code and the audit script.
2. Lock: fit every model on the 432 development participants and save the fitted pipelines with SHA-256 receipts. This step reads no confirmation data. The sanitized lock receipt is committed as `docs/results/confirmation-lock.json` before step 3.
3. Build: download and validate the 104 scans. This step reads no model.
4. Score once: check every receipt, apply each locked model, run the analysis below. The command refuses to write into a non-empty directory, and the protocol allows one scoring run.
5. Audit: an independent script re-predicts every participant from the locked files and recomputes metrics and exact tests with separate code.

Steps 2 to 5 are run as:

```bash
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation lock --output-dir results/confirmation-lock-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation export --source results/confirmation-lock-v1 --output docs/results/confirmation-lock.json
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation build --output-dir data/cohort/confirmation-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation score --lock-dir results/confirmation-lock-v1 --output-dir results/confirmation-score-v1
uv run --locked --extra quantum python scripts/audit_confirmation.py --lock-dir results/confirmation-lock-v1 --score-dir results/confirmation-score-v1 --output-dir results/confirmation-audit-v1
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation export --source data/cohort/confirmation-v1 --output docs/results/confirmation-dataset.json
uv run --locked --extra quantum python -m quantum_neuro_ml.confirmation export --source results/confirmation-score-v1 --output docs/results/confirmation-result.json
```

The exports keep aggregates and hashes. Participant-level predictions, scan records and manifests stay in the ignored local directories.

Before freezing, the full pipeline ran end to end against a synthetic confirmation set of random features with fake participant IDs. That dry run found one bug: the custom readouts were pickled under `__main__`, so the audit could not load them. They were moved to `readouts.py`, and a test now guards the import path. The dry run never read the real confirmation participants.

## Locked models

Every model uses the development pipeline and grids from [`config/experiments-v2.json`](../config/experiments-v2.json). Hyperparameters are chosen by balanced accuracy in 3-fold `GroupKFold` over all seven development acquisition groups. The selected setting is then refit on all 432 participants. The decision threshold stays where development put it: the model predicts autism when its decision function is above zero. Nothing is re-tuned on confirmation data, and no harmonisation step exists that could leak site information [30].

| Model | Role | Input | Readout and grid |
|---|---|---|---|
| `full_edge_logistic` | primary | 19,900 raw Fisher-z edges, standardized | L2 logistic, C ∈ {0.001, 0.01, 0.1, 1} |
| `raw_pca4_quantum_s42` | key secondary | 4 PCA coordinates, seed 42, angle-mapped | 4-qubit fidelity kernel SVM, C ∈ {0.1, 1, 10, 100}, depth ∈ {1, 2} |
| `raw_pca4_logistic_s42` | key secondary | same coordinates | logistic, C grid as above |
| `raw_pca4_rbf_s42` | key secondary | same coordinates | RBF SVM, C ∈ {0.1, 1, 10, 100}, γ ∈ {0.025, 0.25, 2.5} |
| `raw_pca4_laplacian_s42` | secondary | same coordinates | Laplacian-kernel SVM, same C and γ grids |
| `raw_pca4_forest_s42` | secondary | same coordinates | random forest, 500 trees, max depth ∈ {2, 4, none}, min leaf ∈ {1, 5, 10} |
| `raw_pca4_product_s42` | secondary | same coordinates | the quantum circuit with its IsingZZ entangling gates removed |
| `covariates_logistic` | control | age, age², sex, mean FD | logistic |
| `residual_full_edge_logistic` | secondary | edges after nuisance residualization fitted on development data only | logistic |
| `residual_pca4_quantum_s42`, `residual_pca4_logistic_s42` | secondary | residualized PCA4 | as above |
| `raw_pca4_{quantum,logistic,rbf}_s{137,2026}` | sensitivity | PCA seeds 137 and 2026 | as above |

The Laplacian, forest and product-state arms are new. The QML benchmarking literature asks for an entanglement ablation and a declared set of tuned classical comparators rather than one nominated baseline [39][43][45]. Removing the entangling gates leaves a depth-1 kernel equal to a product of cos²(Δ/2) terms, which a unit test checks against the simulator. To second order that kernel is an RBF with γ = 0.25 per coordinate, a value inside the RBF grid, so the classical and quantum bandwidths are matched [34].

The "best classical" comparator is whichever of the four classical PCA4 arms (logistic, RBF, Laplacian, forest) has the highest inner-CV balanced accuracy at lock time, with ties broken by protocol order. The choice uses development data only and is recorded in the lock receipt.

A dry run of the lock on development data gave these inner-CV balanced accuracies, which the official lock will recompute: full-edge logistic 0.700, PCA4 quantum 0.578, PCA4 logistic 0.591, PCA4 RBF 0.586, Laplacian 0.607, forest 0.615, product-state ablation 0.608. In this 3-fold grouped CV the quantum kernel ranks last among the PCA4 arms, before any confirmation data are seen.

## Hypotheses and decision rules

The confirmation set supports one confirmatory question. All tests are one-sided at α = 0.025, and the hypotheses form a fixed sequence: each is tested only if the previous one reached a positive outcome, so no alpha is split [21].

H1 (primary). The locked full-edge logistic model has pooled balanced accuracy above 0.5. The test is the exact label-permutation test. With both margins fixed, balanced accuracy increases strictly with true positives, so the permutation p-value equals the one-sided hypergeometric tail [19]. The conservative 95% interval is the union of a class-stratified participant bootstrap and a site-cluster bootstrap [16].

| H1 outcome | Rule |
|---|---|
| confirmed | p < 0.025 and the conservative interval's lower bound is above 0.5 |
| failed | the conservative interval's upper bound is below 0.60 |
| inconclusive | anything else |

H2. The locked PCA4 quantum kernel has higher pooled balanced accuracy than the matched PCA4 logistic model. H3. The same kernel beats the best classical comparator. Both use a class-stratified exact McNemar test. Discordant autism and control participants carry the different weights that balanced accuracy gives them, and the decision uses the mid-p value, which holds nominal size better than the exact conditional test [17][14].

| H2 / H3 outcome | Rule |
|---|---|
| supported | tested, and mid-p < 0.025 |
| contradicts the development effect | tested, and the paired stratified-bootstrap 95% upper bound is below +3 points |
| inconclusive (underpowered) | anything else |
| not tested | the previous hypothesis did not reach a positive outcome |

Each paired comparison also reports the Bayesian-bootstrap posterior probability that the difference lies above, inside or below a ±3-point region of practical equivalence [20][22]. The 3-point margin is our choice; no source sets it. DeLong's test covers the AUROC difference [15].

## Precision, and what to expect

Simulations at 52 participants per class give these figures [CALC]:

| Quantity | Value |
|---|---|
| 95% interval full width for balanced accuracy | 0.18 to 0.19 |
| H1 power if true BA is 0.60 / 0.65 / 0.69 | 0.57 / 0.89 / 0.98 |
| Power for a 5-point paired gain (H2, H3) | 0.13 to 0.19 (mid-p McNemar) |
| Interval inflation from site clustering at ICC 0.05 | about ×1.23 |

Two consequences follow. First, H2 and H3 are expected to be inconclusive even if the development effect is real. A non-significant result will be reported as underpowered, never as evidence of no difference [20]. Second, the development effect is smaller on this study's metric than the headline suggests. The quoted +5 points is a mean of per-site balanced accuracies. On pooled out-of-fold predictions, the metric used here, the development gap between the quantum kernel and matched logistic was +2.0 points (60.1% vs 58.1%), below the +3-point smallest effect of interest.

Most earlier ABIDE I cross-site studies report 60 to 71% accuracy [24][25][26][29][31], and one blinded challenge lost about 0.08 AUC on a new site [27]. The expected pooled balanced accuracy for the primary model is in the low to mid 60s. A primary result above 72% will trigger a leakage check before anyone interprets it.

## Reported alongside the hypotheses

- For every model: pooled balanced accuracy, AUROC, sensitivity and specificity with both bootstrap intervals, and the exact above-chance p-value.
- Calibration for models with probabilities: Brier score, calibration-in-the-large and calibration slope. Class weighting moves calibration-in-the-large by design.
- Per-site counts and correct classifications as descriptives only. Four sites have three or fewer participants, and three (CALTECH, SBL, STANFORD) contain one diagnosis only.
- A within-site label permutation of the primary model (10,000 permutations) as a sensitivity check on site-linked label structure.
- The covariates-only model, which shows how much age, sex and motion alone predict on these sites.
- Lock-time Gram diagnostics from development data: off-diagonal mean, effective rank, centered target alignment, and the geometric difference between each classical kernel and the quantum kernel [33][37].
- A shot-noise analysis for the PCA4 quantum kernel: each test-kernel entry is resampled as Binomial(shots, k)/shots at 100, 1,000 and 10,000 shots, 50 times each, with the locked SVM unchanged [41].
- Development-versus-confirmation case mix.
- Every arm, including those that do worse than expected.

## Deviations

Any departure from this protocol will be listed in the results note with its reason and its likely effect. If scoring fails for a technical reason before producing predictions, the fix and the rerun are recorded as a deviation. A run that produced predictions is never repeated to obtain different numbers.

## Interpretation limits

A confirmed H1 means the locked connectivity model separates autism from controls above chance on unseen small ABIDE I sites processed the same way. It says nothing about clinical utility, other pipelines, or ABIDE II. A failed or inconclusive H1 does not by itself invalidate the development result, because the small sites differ in age range, scanners and acquisition [11]. None of the quantum comparisons can establish quantum advantage. At best they show whether a compressed 4-qubit kernel kept its small development edge over matched classical readouts on new participants.
