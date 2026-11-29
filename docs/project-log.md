# Project log

This log records why each decision was made and what each stage produced. Entries in the decision record are dated and appear in order.

## Scope

The project tests hybrid quantum-classical machine learning on functional brain connectivity. Every quantum model is compared with classical models on the same inputs, folds and dimension, and negative and null results are reported with the same care as positive ones. It builds on earlier MSc research on graph neural networks for brain connectivity, published in two IEEE ISBI 2025 papers.

## Status

| Stage | Status | Record |
|---|---|---|
| Cohort and classical reference | Complete: 432 participants in seven acquisition groups | [Cohort audit](cohort-audit.md), [classical results](classical-results.md) |
| Cross-site benchmark and follow-ups | Complete: the audit passed for 17 series, 161 settings and 69,552 held-out rows | [Results report](overnight-results.md) |
| Held-out confirmation | Complete on 2026-11-27: the primary hypothesis was inconclusive | [Confirmation results](confirmation-results.md) |
| IBM Quantum hardware run | Complete on 2026-11-29: noise beyond fog at the kernel level, decisions consistent with fog and shots | [Hardware results](hardware-results.md) |
| ABIDE II external validation | Blocked: the available tables lack the quality fields the cohort policy requires | [Readiness note](external-validation-readiness.md) |

Two questions remain open. The first is validation on ABIDE II once compatible quality fields are available. The second is a new hardware protocol that measures each chain's zero-outcome floor directly, with circuits whose ideal probability of 0000 is zero, and adds readout mitigation.

## Decision record

### 2026-08-01 - Project scope

The project will connect quantum machine learning to neuroimaging and graph-learning experience, rather than reproduce a generic quantum tutorial. The first experiments should remain small enough to run reproducibly on simulators.

### 2026-08-01 - Tracking approach

GitHub is the source of truth. The README exposes the public roadmap, GitHub Issues represent actionable work, and this log captures durable context. A separate Notion workspace is optional and will be added only if it becomes useful for personal reading notes.

### 2026-08-01 - First dataset and evaluation design

ABIDE I was selected because it is public, graph-native after functional-connectivity construction, and multi-site. The primary evaluation will hold out acquisition sites so that scanner/site signal cannot be mistaken for disease generalization. The first quantum models will operate on low-dimensional graph representations; raw fMRI and full 200-node graphs will not be loaded directly into a quantum circuit.

### 2026-10-22 - Connectivity smoke test

Resumed development and added a reproducible download-to-connectivity command. The default integration cohort contains eight participants from NYU and PITT, balanced within site and diagnosis, with PITT held out. The command checks download lengths and local SHA-256 receipts, validates ROI order and signals, and writes Pearson matrices, Fisher-z matrices, and aligned edge features. A cached offline run also completed.

The full manifest still contains 1,035 participants across 20 sites and reproduces the original fingerprint. All 28 automated tests pass. The tests cover numerical edge cases, deterministic cohort selection, damaged caches, truncated downloads, offline reconstruction, and participant separation across sites.

The environment uses Python 3.11 and locked dependencies. Full research inclusion rules remain open; the next step is a cohort quality audit and a written exclusion policy before training classical baselines.

### 2026-10-22 - Cohort freeze and first classical reference

Froze [cohort policy v1](cohort-policy.md) using the PCP motion cutoff, explicit OK ratings from all five manual QC fields, complete age/sex/motion metadata, a 100-timepoint minimum, and minimum acquisition-group counts. Leuven, UCLA, and Michigan's paired samples stay together in every split. [Dataset use and citations](data-use.md) are documented.

Metadata screening retained 434 participants. Two NYU control scans had constant ROI signals, leaving 432 participants across seven acquisition groups. A second build using only cached files reproduced every array, the manifest, and all exclusion decisions. The [cohort audit](cohort-audit.md) records attrition and demographic differences.

The first nested evaluation produced mean balanced accuracy of 69.06% for logistic regression and 69.05% for RBF SVM, with mean AUROC 0.781 and 0.780. The dummy control scored 50% and 0.5 per site. [Full results](classical-results.md) include site variation, descriptive intervals, calibration, and tuning limitations. Motion and sex differences persist after QC; the next controls must assess them before interpreting these scores as disease-related connectivity effects.

All 38 automated tests pass. A separate prediction audit reproduced each site's metrics from saved predictions and confirmed participant and group separation. The [quantum software decision](quantum-stack.md) selects PennyLane for the next stage; no quantum model has been trained.

### 2026-10-22 - Matched quantum and nuisance follow-ups

The original classical run was rebuilt and rerun offline. Its arrays, manifest, exclusion decisions, and 1,296 held-out predictions matched the preserved run; the prediction CSV is byte-identical. The hardened workflow records source, environment, configuration, and input receipts, and rejects changes during a run.

The full-edge logistic reference averaged 69.1% balanced accuracy and 0.781 AUROC across the seven acquisition groups. Age, sex, and motion alone reached 56.3% and 0.625. Fold-fitted nuisance residualization reduced logistic performance to 64.5% and 0.713. This makes nuisance handling central to interpretation, without establishing a causal explanation for the score change.

The four-coordinate fidelity quantum kernel on raw full-data PCA reached about 64.6% balanced accuracy across seeds 42, 137, and 2026. Its mean paired difference was 4.95 points against logistic and 5.70 against RBF SVM; the descriptive seven-site interval against logistic reaches zero, while the interval against RBF remains positive. The signal did not hold at six or eight coordinates or at half and quarter training fractions. Residualized PCA narrowed the difference to classical models.

The trainable four-qubit readout did not consistently match its 19-parameter MLP comparator. A 99-permutation within-site label check placed the logistic reference above all shuffled statistics (empirical one-sided value 0.01). The artifact auditor independently checks the observed predictions and permutation statistic arithmetic, but does not refit every null model.

An ABIDE II metadata-only inventory and offline reproduction both returned 1,007 candidates from 16 readable tables. The inventory lacks the motion and manual QC fields required by the primary cohort policy; no external imaging model was run. One polynomial SVM fit in the first full graph-kernel run remained inside an inner fold for more than nine hours. That partial run is retained as failed; the complete rerun used a fixed solver cap and a copied encoder cache checked by a saved hash manifest. The frozen-encoder graph/readout experiment is complete and is covered by the final audit. See the [current results note](overnight-results.md), [external readiness review](external-validation-readiness.md), and [reproduction steps](reproduction.md).

The final independent audit covers 17 model series, 161 settings, and 69,552 held-out prediction rows, plus the permutation artifacts. All 91 automated tests pass. The aggregate and figures are exported and linked from the results note. The graph readout was below the matched MLP on raw and residual embeddings; the raw PCA4 quantum kernel remains the main exploratory quantum result. The new 16-module classical representation reached 65.3% balanced accuracy, but its modules were unstable across outer folds and it did not outperform the full-edge logistic reference.


### 2026-10-22 - Higher-order edge co-variation representation

Tested a second layer of organization over connectivity edges. In each nested training split, the model selects 256 high-variance edges, clusters their across-participant correlations into 4, 8, or 16 signed modules, and summarizes participants by module. The groups are learned without labels. The 16-module raw logistic model averaged 65.3% balanced accuracy (0.668 AUROC), below the full-edge logistic reference at 69.1%. The matched four-module quantum kernels scored near chance; depth 2 trailed matched logistic by 4.27 points on raw data (descriptive seven-site interval -8.28 to -0.09 points).

A fold-overlap diagnostic found modest module stability: selected-edge Jaccard overlap was 58% to 62%; signed module overlap after matching was 30% to 42%. This limits biological interpretation and motivates independent confirmation with a frozen grouping rule before further optimization. The [protocol](covariation-protocol.md), [results and figures](overnight-results.md), and [reproduction instructions](reproduction.md) record the experiment. The final audit now covers 17 series, 161 settings, and 69,552 predictions, plus the permutation artifacts.


### 2026-11-27 - Locked confirmation on held-out ABIDE I sites

Cohort v1 left 104 ABIDE I participants unused who passed every quality rule and were excluded only for small acquisition-group size. A literature review on external validation, small-sample statistics, ABIDE cross-site results and quantum-kernel benchmarking shaped a [frozen protocol](confirmation-protocol.md). It set one confirmatory hypothesis (the full-edge logistic model beats chance at one-sided α = 0.025), gated quantum comparisons, and controls the QML literature asks for: an entanglement ablation, a declared classical comparator set, Gram diagnostics and a shot-noise analysis. The protocol, the locked-model receipt and the dataset receipt were committed in that order before scoring.

The frozen scan rules removed all 18 OHSU scans (78 timepoints) and three SDSU scans, leaving 83 participants. The single scoring run gave the full-edge model 60.7% balanced accuracy (AUROC 0.694; exact p = 0.042; conservative interval 50.4% to 73.4%), so H1 was inconclusive and the quantum hypotheses were not tested. Descriptively, the PCA4 quantum kernel scored 65.6%, the entanglement-free version 64.0% and the inner-CV-selected random forest 61.0%. Finite-shot estimation reduced the quantum kernel to 60.4% at 10,000 shots. An independent audit re-predicted all 1,411 rows from the locked files and passed. See the [results note](confirmation-results.md).


### 2026-11-29 - Locked quantum kernel on IBM Quantum hardware

Every quantum result so far came from exact simulation, and the confirmation study showed that finite shots alone cut the kernel's balanced accuracy to 55.4% at 1,000 shots. A [frozen protocol](hardware-protocol.md) set three questions for a run on IBM's free plan: whether device noise acts like the depolarizing fog that standard kernel corrections assume, whether it moves predictions beyond sampling noise, and what a full run costs. The protocol, a label-free task file, the timing pilot and the run receipt were each committed and pushed before the next stage.

On `ibm_kingston`, 20 parallel 4-qubit chains measured all 26,809 test-by-support-vector entries in 1,361 circuits at 1,000 shots, using 372 quantum seconds (390 with the pilot). The kernel-level outcome was "noise beyond fog": corrected entries carried 4.3 times the error fog and shots predict, mostly excess probability on the all-zero outcome. The decision-level outcome was "consistent with fog and shots": 22 of 83 predictions changed, against 17 to 32 for a noiseless device at the same shots. Balanced accuracy fell to 51.2% and AUROC to 0.484, both descriptive. See the [results note](hardware-results.md).
