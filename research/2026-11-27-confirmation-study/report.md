# Designing the locked confirmation study

Literature review, 2026-11-27. It compares methods and sets out the design decisions behind `docs/confirmation-protocol.md`.

## Summary

A one-shot test of locked models on the 104 QC-passing ABIDE I participants from small sites counts as external evaluation under TRIPOD+AI and PROBAST+AI, because none of those participants informed development [1][2]. The data come from the same consortium and pipeline, so the test speaks to reproducibility more than to transportability [4][5]. The sample supports one confirmatory question. At about 50 per class, a balanced-accuracy (BA) interval is roughly ±9 points [10][CALC]. A test that the full-edge logistic model beats chance has 89 to 98% power if its true BA is 0.65 to 0.69 [CALC]. A test that the 4-qubit kernel beats its matched classical model by 5 points has only 10 to 24% power [CALC]. The quantum comparison therefore belongs in a gated, pre-registered estimation tier with explicit "supports / contradicts / inconclusive" rules. It should run alongside the controls the QML benchmarking literature asks for: an entanglement ablation, a declared set of tuned classical comparators, and Gram-matrix diagnostics [37][39][43].

The search ran 55 queries and returned 357 hits. We screened titles and abstracts of those hits, read 53 works in full or in abstract, and cite 46 of them here. A second pass checked every claim against its source and found 74 of 86 fully supported, 11 partly supported and 1 wrong. All 12 were corrected, and all 46 cited works were confirmed to exist with matching metadata. Some queries were exploratory web searches whose hit counts were not recorded, so 357 is a floor.

## 1. What kind of validation this is

PROBAST+AI defines external validation as performance "estimated using participant data that were not used for development (including internal validation) of the model" [2]. TRIPOD+AI avoids the word "validation" for held-out data and calls it "evaluation data" [1]. The 104 participants meet the no-overlap condition: cohort v1 excluded them only by the site-size rule, and no model, transform or hyperparameter search ever used them.

Steyerberg and Harrell call leave-one-centre-out "internal-external" validation. They add that "if the external data set is very similar to the development data set, the assessment is for reproducibility rather than for transportability" [4]. Debray et al. place validation samples on a scale "ranging from reproducibility to transportability", judged by case-mix differences [5]. Same consortium, same C-PAC pipeline and same QC rules put this test near the reproducibility end. No source classifies this exact case; that placement is our inference. The protocol should name it "external evaluation on held-out ABIDE I sites (same consortium and pipeline)" and include a case-mix table, as TRIPOD+AI item 16 requires [1].

The reporting items that matter here are TRIPOD+AI item 10 (justify the evaluation sample size), 12e (all performance measures, including calibration), 12g (how predictions were computed), 18c/18d (protocol and registration) and 12d/23b (heterogeneity across clusters) [1]. PROBAST+AI adds signalling questions on leakage (4.5), sample size (4.2) and appropriate evaluation including calibration (4.7) [2]. TRIPOD-Cluster asks for performance "overall and for each cluster" and for heterogeneity results [7].

## 2. Sample size and precision

Rules of thumb ask for at least 100 events and 100 non-events for discrimination, and 200 of each for calibration curves [3][6]. Riley et al. call these rules "problematic, because they are not specific to either the model or the clinical setting" and recommend a precision-based calculation instead [3]. With 49 autism and 55 control participants, this study has about half the first rule. The honest response is to state the expected precision rather than claim adequacy.

Varoquaux reports error bars of about ±10% for 100 samples [10]. Our own calculation for 52 per class gives a BA standard error of 0.045 to 0.048 and a 95% half-width of 0.089 to 0.094 for true BA between 0.69 and 0.60. A class-stratified bootstrap reproduces those widths to within 0.006. AUROC intervals are slightly wider, at 0.18 to 0.21 in full width [CALC], and Hanley and McNeil give the closed-form standard error used for them [18].

| Quantity at n = 104 (52/52) | Value |
|---|---|
| 95% CI full width, BA 0.60 / 0.65 / 0.69 | 0.188 / 0.183 / 0.178 [CALC] |
| Power, BA > 0.5, one-sided α = 0.025, true BA 0.60 / 0.65 / 0.69 | 0.57 / 0.89 / 0.98 [CALC] |
| Power, 5-point paired BA gain, exact McNemar, 20 to 35% discordance | 0.10 to 0.15 [CALC] |
| Power, same gain, mid-p McNemar | 0.13 to 0.19 [CALC] |
| Power, same gain, paired bootstrap CI excludes 0 (20% and 30% discordance) | 0.14 to 0.24 [CALC] |
| Power, matched AUROC gain, DeLong | 0.19 to 0.38 [CALC] |
| CI width inflation from site clustering, ICC 0.02 / 0.05 / 0.10 | ×1.10 / ×1.23 / ×1.42 [CALC] |

These power figures come from simulations in `findings/confirmation-stats-calc.py`. No source compares McNemar, bootstrap and DeLong power directly.

One caution came out of checking the development numbers against this table. The development figure of +5 points for the quantum kernel over matched PCA4 logistic is a mean of per-site BAs. On pooled out-of-fold predictions, the metric this confirmation uses, the gap was +2.0 points (60.1% vs 58.1%). Power to detect a 2-point gain at n = 104 is lower than anything in the table.

## 3. Statistical methods for a single locked test

For a classifier run once on a fixed test set, Dietterich found McNemar's test "the only test with acceptable type I error" among those he compared [14]. Fagerland et al. found that the exact conditional McNemar test "did not perform well" in their scenarios, while the mid-p version kept nominal size [17]. Our simulation agrees: the exact test ran at 0.026 to 0.033 for a nominal 0.05, and mid-p at 0.044 to 0.048 [CALC]. For balanced accuracy the discordant pairs carry different weights in the two classes. The protocol therefore uses a class-stratified version: two independent binomials, enumerated exactly, with a mid-p value.

A label-permutation test asks "whether the classifier has found a real class structure in the data" [19]. For a fixed classifier and fixed margins, BA rises strictly with true positives. The permutation p-value for BA therefore equals the one-sided hypergeometric (Fisher) tail, and the protocol computes it exactly instead of by Monte Carlo. We derived and unit-tested that equivalence ourselves; no source states it.

DeLong's method handles AUROCs "based on tests performed on the same individuals" [15], so it is the paired AUROC test. Brodersen et al. support balanced accuracy for hierarchical classification data because it "avoids inflated accuracy estimates for imbalanced data sets" [23].

Clustering by site matters even when sites are small. In our simulation at ICC 0.15, a participant-level bootstrap covered the true BA 75% of the time against 90% for a site-cluster bootstrap [CALC]. Field and Welsh show the cluster bootstrap is consistent "under both the transformation and the random-effect model" [16]. With nine sites, four of them under five participants, neither interval is reliable on its own, so the protocol reports their union as the conservative interval. TRIPOD-Cluster and Riley et al. recommend random-effects summaries with prediction intervals across clusters [7][8]. None of the sources we read gives a minimum cluster size for that, and sites of one to three people cannot support it, so per-site results stay descriptive.

On multiplicity, the FDA's guidance describes fixed-sequence testing: endpoints are tested "in a predefined order, all at the same significance level alpha", with "no further testing once the sequence breaks", and the method "does not require any alpha adjustment" [21]. Benavoli et al. argue that "two methods that are not statistically significantly different are not necessarily equivalent" and use a region of practical equivalence (ROPE) [20]. Their correlated t-test targets repeated cross-validation, so only the ROPE idea carries over. The Bayesian bootstrap supplies the posterior for a single test set [22]. Its Dirichlet-weight definition was not quoted because only the abstract was retrievable.

## 4. What earlier ABIDE studies predict

Most cross-site results on ABIDE I fall between 60 and 71% accuracy. Nielsen et al. used pooled leave-one-out rather than leave-site-out, and one 2026 preprint reports 82.0% leave-site-out accuracy, far above every other figure; we read only its abstract and treat it as unverified [46].

| Study | Data | Evaluation | Result |
|---|---|---|---|
| Nielsen 2013 [25] | 964 subjects, 16 sites | pooled leave-one-out | 60.0% accuracy |
| Abraham 2017 [24] | 871 subjects | inter-site (leave-site-out) | 66.8% accuracy (chance 53.7%) |
| Heinsfeld 2018 [26] | 1,035 subjects, CC200, C-PAC | leave-site-out | 0.65 accuracy (10-fold CV: 0.70) |
| Ingalhalikar 2021 [29] | 988 subjects, 18 sites, CC200 | leave-site-out | 65.99% unharmonised, 71.35% with ComBat |
| Poudel 2026 [31] | 1,035 subjects, 20 site folds, CC200, C-PAC | leave-site-out | linear SVM 0.671 accuracy |
| Traut 2022 [27][28] | 2,117 subjects, challenge | blinded private set, then new site | AUC 0.80, then 0.721 at EU-AIMS |
| Dadi 2019 [32] | 866 subjects | random shuffle-split (contrast only) | median AUC 69.7% |

The development estimate of 69.1% site-mean BA (site-mean AUROC 0.78; pooled BA 69.0%, pooled AUROC 0.76) sits at the top of that range. Traut et al. saw AUC fall by about 0.08 on a site added after their challenge and called the biomarkers "fragile in the face of dataset shifts" [27]. Abraham et al. found inter-site accuracy still rising at 690 training subjects [24], and Traut et al. found no plateau with sample size [28]. A reasonable expectation for the confirmation set is a pooled BA in the low-to-mid 60s, with a result above about 72% treated as a prompt to check for leakage.

Two warnings carry over. First, Serra et al. found that harmonisation fitted on the whole dataset scored higher than training-only harmonisation, which they attribute to leakage [30]. The locked pipeline has no harmonisation step, and every scaler, PCA and residualiser is fitted on development data only. Second, Scheinost et al. note that "if a model fails to generalize to a novel dataset, it may not be because the model is invalid" [11]. Small sites differ in age range and scanner, so a drop does not by itself mean the development result was wrong.

One of the first quantum studies on ABIDE with leave-site-out evaluation (the authors' phrase is "among the first") found mostly parity. Its 8-qubit kernels were statistically indistinguishable from an RBF kernel given the same 8 features (0.58 to 0.62 accuracy), while a trainable quantum kernel gained 0.064 AUC over its classical twin [31]. Under shot sampling, QSVM accuracy dropped to 0.593 only at 128 shots; 256 to 8,192 shots gave 0.622 to 0.643 [31]. It is an unreviewed preprint.

## 5. Quantum kernel validation pitfalls

At 4 qubits, exponential concentration is not the risk. Thanasilp et al. show that, under stated conditions, kernel values concentrate exponentially as qubit count grows [33], and the development Gram matrix has a mean off-diagonal value of 0.138 against a 1/16 floor (lock-time diagnostic, development data only). Bandwidth is the risk. Shaydulin and Wild show that bandwidth "can be controlled by rescaling the datapoints" [34]. Canatar et al. show it can take a model "from provably not being able to generalize ... to good generalization" [35]. Bowles et al. found that most quantum kernels in their 160-dataset benchmark behaved much like a Gaussian-kernel SVM [39].

The locked circuit maps each standardised PCA coordinate z to π·tanh(z/2). Without the entangling layer, the depth-1 kernel is a product of cos²(Δ/2) terms, a classical "shift-invariant product of cosines" [43]. To second order cos²(Δ/2) ≈ exp(−Δ²/4), an RBF with γ = 0.25 per coordinate. That value sits inside the RBF comparator's grid (γ ∈ {0.025, 0.25, 2.5}), so the bandwidths are matched. The derivation is ours, and a unit test checks the closed form against the simulator.

Bowles et al. also found that "removing entanglement from a quantum model often results in as good or better performance" and that "out-of-the-box classical machine learning models outperform the quantum classifiers" [39]. Encoding-based models are partial Fourier series whose frequencies the encoding fixes [38]. For variational re-uploading models, classical surrogates "create a natural benchmark the quantum model has to outperform" [36]. Random Fourier features can dequantise quantum kernel models under stated conditions [42], and shift-invariant embedding kernels fall under random-Fourier-feature universality results [44]. Huang et al. propose a geometric difference between quantum and classical Gram matrices. A small value guarantees a classical method does as well "independent of the function values or labels" [37].

Two 2026 preprints show how comparator choice creates or erases apparent advantage. In one, a +0.17 gap over a tuned RBF fell to +0.002 against a random forest, and a Laplacian kernel beat the Gaussian [43]. In the other, tuned tree ensembles matched or beat the quantum models [45]. Both are unreviewed (grade C). Schuld and Killoran question whether "beating" classical models should dominate QML research at all [40].

Shot noise leaves the exact-simulation result untouched, but it decides whether the kernel could run on hardware. Gentinetta et al. show finite-shot kernel estimation has "a major impact" on training complexity [41]. A small sensitivity analysis with binomially sampled test-kernel entries is cheap and shows how far the exact result is from anything runnable.

## Recommendations adopted in the protocol

| # | Recommendation | Sources |
|---|---|---|
| 1 | Name it external evaluation on held-out sites of the same consortium and pipeline; include a case-mix table | [1][2][4][5] |
| 2 | Freeze protocol, code and analysis script in a commit; lock and hash models before building the confirmation data; use the set once | [12][13][1] |
| 3 | One confirmatory hypothesis: full-edge logistic BA > 0.5, exact permutation (hypergeometric) test, one-sided α = 0.025 | [19][14][CALC] |
| 4 | Conservative 95% interval: union of class-stratified participant and site-cluster bootstraps | [16][7][CALC] |
| 5 | Quantum comparisons gated by fixed sequence, class-stratified mid-p McNemar, labelled underpowered | [21][17][14] |
| 6 | Smallest effect of interest +3 BA points (our choice; no source sets the margin); Bayesian-bootstrap ROPE summary | [20][22] |
| 7 | Controls: entanglement ablation, declared classical set (logistic, RBF, Laplacian, random forest) with best chosen by inner CV, covariates-only model | [39][43][45] |
| 8 | Lock-time Gram diagnostics: concentration, effective rank, target alignment, geometric difference | [33][37][43] |
| 9 | Shot-noise sensitivity as a secondary analysis | [41] |
| 10 | Report AUROC, sensitivity, specificity and calibration; per-site results descriptive only | [1][2][7] |
| 11 | Report all arms, including failures, and every deviation | [13][39] |

## Open problems and gaps

- No source classifies held-out sites of the same consortium and pipeline as external, internal-external or geographic validation. The label in section 1 is an inference.
- No published pre-registered QML evaluation exists that we could find. The closest work is two unreviewed 2026 preprints [43][45].
- No source gives a minimum cluster count or size for a random-effects summary of performance.
- Full texts of Poldrack 2020, Varoquaux 2018, Woo 2017, Rubin 1981, Field and Welsh 2007 and the NeuroImage version of Traut 2022 were not accessible. Claims from them rest on abstracts, or on the medRxiv text for Traut.
- Per-site leave-site-out numbers for the small ABIDE sites (Caltech, KKI, Stanford, SBL, OHSU) were not extracted. Heinsfeld's table and text disagree on which sites are weakest [26].
- The power figures and the design-effect formula are our simulations and arithmetic, not sourced results.

This report is a research aid. Read each paper before citing it in a manuscript.

## Sources

Grades: A top venue, B other peer-reviewed or strong preprint, C preprint without signals, D grey literature. "Abstract" marks claims read from the abstract only.

1. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement. BMJ 2024;385:e078378. doi:10.1136/bmj-2023-078378. Grade A. "Identify any differences between the development and evaluation data in healthcare setting, eligibility criteria, outcome, and predictors."
2. Moons KGM, Damen JAA, Kaul T, et al. PROBAST+AI. BMJ 2025;388:e082505. doi:10.1136/bmj-2024-082505. Grade A. "In external validation, model performance is estimated using participant data that were not used for development (including internal validation) of the model."
3. Riley RD, Snell KIE, Archer L, et al. Evaluation of clinical prediction models (part 3): sample size for external validation. BMJ 2024;384:e074821. doi:10.1136/bmj-2023-074821. Grade A. "at least 100 events and 100 non-events ... a minimum of 200 events and 200 non-events to derive calibration plots"; rules of thumb "are problematic, because they are not specific to either the model or the clinical setting".
4. Steyerberg EW, Harrell FE. Prediction models need appropriate internal, internal-external, and external validation. J Clin Epidemiol 2016;69:245-247. doi:10.1016/j.jclinepi.2015.04.005. Grade A. "If the external data set is very similar to the development data set, the assessment is for reproducibility rather than for transportability."
5. Debray TPA, Vergouwe Y, Koffijberg H, et al. A new framework to enhance the interpretation of external validation studies. J Clin Epidemiol 2015;68:279-289. doi:10.1016/j.jclinepi.2014.06.018. Grade A, abstract. "on a scale ranging from reproducibility to transportability by evaluating their corresponding case-mix differences."
6. Collins GS, Ogundimu EO, Altman DG. Sample size considerations for the external validation of a multivariable prognostic model. Stat Med 2016;35:214-226. doi:10.1002/sim.6787. Grade A, abstract. "externally validating a prognostic model requires a minimum of 100 events and ideally 200 (or more) events."
7. Debray TPA, Collins GS, Riley RD, et al. TRIPOD-Cluster explanation and elaboration. BMJ 2023;380:e071058. doi:10.1136/bmj-2022-071058. Grade A. "Report performance measures (with uncertainty intervals) for the prediction model, overall and for each cluster."
8. Riley RD, Ensor J, Snell KIE, et al. External validation of clinical prediction models using big datasets. BMJ 2016;353:i3140. doi:10.1136/bmj.i3140. Grade A. "multiple external validation studies are needed to fully appreciate the generalisability of a prediction model."
9. Poldrack RA, Huckins G, Varoquaux G. Establishment of best practices for evidence for prediction. JAMA Psychiatry 2020;77:534. doi:10.1001/jamapsychiatry.2019.3671. Grade A, abstract. "prediction analyses should not be performed with samples smaller than several hundred observations."
10. Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. NeuroImage 2018;180:68-77. doi:10.1016/j.neuroimage.2017.06.061. Grade A, abstract. "sample sizes of many neuroimaging studies inherently lead to large error bars, eg ±10% for 100 samples."
11. Scheinost D, Noble S, Horien C, et al. Ten simple rules for predictive modeling of individual differences in neuroimaging. NeuroImage 2019;193:35-45. doi:10.1016/j.neuroimage.2019.02.057. Grade A. "if a model fails to generalize to a novel dataset, it may not be because the model is invalid."
12. Gallitto G, Englert R, Kincses B, et al. External validation of machine learning models: registered models and adaptive sample splitting. GigaScience 2025;14:giaf036. doi:10.1093/gigascience/giaf036. Grade B. "model discovery and external validation should be separated by the public disclosure (e.g., preregistration) of feature processing steps and model weights."
13. Hofman JM, Chatzimparmpas A, Sharma A, et al. Pre-registration for predictive modeling. arXiv:2311.18807v1, 2023. Grade C. "The test set, however, is meant to be used once and only once."
14. Dietterich TG. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 1998;10:1895-1923. doi:10.1162/089976698300017197. Grade A. "For algorithms that can be executed only once, McNemar's test is the only test with acceptable type I error."
15. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated ROC curves. Biometrics 1988;44:837-845. doi:10.2307/2531595. Grade A. "When two or more empirical curves are constructed based on tests performed on the same individuals, statistical analysis on differences between curves must take into account the correlated nature of the data."
16. Field CA, Welsh AH. Bootstrapping clustered data. JRSS B 2007;69:369-390. doi:10.1111/j.1467-9868.2007.00593.x. Grade A, abstract. "the cluster bootstrap gives consistent estimates under both the transformation and the random-effect model."
17. Fagerland MW, Lydersen S, Laake P. The McNemar test for binary matched-pairs data: mid-p and asymptotic are better than exact conditional. BMC Med Res Methodol 2013;13:91. doi:10.1186/1471-2288-13-91. Grade B. "The exact conditional test and the asymptotic test with continuity correction did not perform well for any of the considered scenarios."
18. Hanley JA, McNeil BJ. The meaning and use of the area under a ROC curve. Radiology 1982;143:29-36. doi:10.1148/radiology.143.1.7063747. Grade A. "rapid closed-form expressions for the approximate magnitude of the sampling variability."
19. Ojala M, Garriga GC. Permutation tests for studying classifier performance. JMLR 2010;11:1833-1863. Grade A. "The first test assess whether the classifier has found a real class structure in the data; the corresponding null distribution is estimated by permuting the labels in the data."
20. Benavoli A, Corani G, Demšar J, Zaffalon M. Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. JMLR 2017;18(77):1-36. Grade A. "The interval [-0.01, 0.01] thus defines a region of practical equivalence (rope)"; "two methods that are not statistically significantly different are not necessarily equivalent."
21. U.S. Food and Drug Administration. Multiple Endpoints in Clinical Trials: Guidance for Industry. October 2022. https://www.fda.gov/media/162416/download. Grade D. "A fixed-sequence statistical testing procedure tests endpoints in a predefined order, all at the same significance level alpha"; "does not require any alpha adjustment of the individual tests."
22. Rubin DB. The Bayesian bootstrap. Ann Stat 1981;9:130-134. doi:10.1214/aos/1176345338. Grade A, abstract. "the Bayesian bootstrap simulates the posterior distribution of the parameter."
23. Brodersen KH, Mathys C, Chumbley JR, et al. Bayesian mixed-effects inference on classification performance in hierarchical data sets. JMLR 2012;13:3133-3176. Grade A. "balanced accuracy, which avoids inflated accuracy estimates for imbalanced data sets."
24. Abraham A, Milham MP, Di Martino A, et al. Deriving reproducible biomarkers from multi-site resting-state data: an autism-based example. NeuroImage 2017;147:736-745. doi:10.1016/j.neuroimage.2016.10.045. Grade A. "the highest accuracy obtained on the whole dataset is 66.8%."
25. Nielsen JA, Zielinski BA, Fletcher PT, et al. Multisite functional connectivity MRI classification of autism: ABIDE results. Front Hum Neurosci 2013;7:599. doi:10.3389/fnhum.2013.00599. Grade B. "we achieved the highest overall accuracy (60.0%)."
26. Heinsfeld AS, Franco AR, Craddock RC, et al. Identification of autism spectrum disorder using deep learning and the ABIDE dataset. NeuroImage Clin 2018;17:16-23. doi:10.1016/j.nicl.2017.08.017. Grade B. "a mean classification accuracy of 70%"; leave-one-site-out mean 0.65.
27. Traut N, Heuer K, Lemaitre G, et al. Insights from an autism imaging biomarker challenge. NeuroImage 2022;255:119171. doi:10.1016/j.neuroimage.2022.119171. Grade A, abstract. "although with a lower prediction accuracy (AUC=0.72) ... biomarkers fragile in the face of dataset shifts."
28. Traut N, Heuer K, Lemaitre G, et al. Same title, medRxiv v3, 2022. doi:10.1101/2021.11.24.21266768. Grade C (preprint of 27). "A total of 2,117 subjects were included"; "The combined predictor reached an AUC of 0.80"; "prediction accuracy was not reaching a plateau."
29. Ingalhalikar M, Shinde S, Karmarkar A, et al. Functional connectivity-based prediction of autism on site harmonized ABIDE dataset. IEEE TBME 2021. doi:10.1109/TBME.2021.3080259. Grade B. ANN leave-site-out 65.99% without and 71.35% with ComBat.
30. Serra G, Mainas F, Golosio B, et al. Effect of data harmonization of multicentric dataset in ASD/TD classification. Brain Inform 2023. doi:10.1186/s40708-023-00210-x. Grade B, abstract. Whole-dataset harmonisation scored higher; training-only and none scored alike.
31. Poudel et al. Quantum versus classical machine learning for neuropsychiatric disorders: a feature-matched multi-cohort evaluation. arXiv:2610.21344v1, 2026. Grade C. "SVM (Linear), full corr. ... 0.671 ± 0.036 accuracy."
32. Dadi K, Rahim M, Abraham A, et al. Benchmarking functional connectome-based predictive models for resting-state fMRI. NeuroImage 2019. doi:10.1016/j.neuroimage.2019.02.062. Grade A. ABIDE AUC 57.4% / 69.7% / 75.3% (5th / median / 95th percentile).
33. Thanasilp S, Wang S, Cerezo M, Holmes Z. Exponential concentration in quantum kernel methods. Nat Commun 2024;15:5200. doi:10.1038/s41467-024-49287-w. Grade A. "values of quantum kernels over different input data can be exponentially concentrated (in the number of qubits) towards some fixed value."
34. Shaydulin R, Wild SM. Importance of kernel bandwidth in quantum machine learning. Phys Rev A 2022;106:042407. doi:10.1103/PhysRevA.106.042407. Grade A. "the bandwidth can be controlled by rescaling the datapoints."
35. Canatar A, Peters E, Pehlevan C, et al. Bandwidth enables generalization in quantum kernel models. Transactions on Machine Learning Research, 2023 (arXiv:2206.06686v3 read). Grade A. "changing the value of the bandwidth can take a model from provably not being able to generalize to any target function to good generalization for well-aligned targets."
36. Schreiber FJ, Eisert J, Meyer JJ. Classical surrogates for quantum learning models. Phys Rev Lett 2023;131:100803. doi:10.1103/PhysRevLett.131.100803. Grade A. "they create a natural benchmark the quantum model has to outperform."
37. Huang HY, Broughton M, Mohseni M, et al. Power of data in quantum machine learning. Nat Commun 2021;12:2631. doi:10.1038/s41467-021-22539-9. Grade A. "If the geometric difference is small, then a classical ML method is guaranteed to provide similar or better performance in prediction on the data set, independent of the function values or labels."
38. Schuld M, Sweke R, Meyer JJ. Effect of data encoding on the expressive power of variational quantum machine learning models. Phys Rev A 2021;103:032430. doi:10.1103/PhysRevA.103.032430. Grade A. "a quantum model as a partial Fourier series in the data."
39. Bowles J, Ahmed S, Schuld M. Better than classical? The subtle art of benchmarking quantum machine learning models. arXiv:2403.07059v2, 2024. Grade B. "out-of-the-box classical machine learning models outperform the quantum classifiers. Moreover, removing entanglement from a quantum model often results in as good or better performance."
40. Schuld M, Killoran N. Is quantum advantage the right goal for quantum machine learning? PRX Quantum 2022;3:030101. doi:10.1103/PRXQuantum.3.030101. Grade A. "whether quantum advantage and the narrative of 'beating' classical machine learning should continue to dominate the literature."
41. Gentinetta G, Thomsen A, Sutter D, Woerner S. The complexity of quantum support vector machines. Quantum 2024;8:1225. doi:10.22331/q-2024-01-11-1225. Grade A, abstract. "the training algorithms are affected by statistical uncertainty, which has a major impact on their complexity."
42. Sahebi et al. On dequantization of supervised quantum machine learning via random Fourier features. arXiv:2505.15902v3, 2025. Grade B, abstract. Bounds on "the true risk gap between classical RFF models and quantum models."
43. Saad, Toufah, El Hafidi. Quantum kernels on breast data: concentration, surrogates, and two ways an advantage gets manufactured. arXiv:2611.32942v1, 2026. Grade C. "a product state with no entanglement and whose kernel is a classical shift-invariant product of cosines"; "Comparator choice and selection each produce effects larger than any quantum-classical difference we measured."
44. Gil-Fuster E, Eisert J, Dunjko V. On the expressivity of embedding quantum kernels. Mach Learn Sci Technol 2024;5:025003. doi:10.1088/2632-2153/ad2f51. Grade A, abstract. Shift-invariant kernels are universal under efficient Fourier sampling.
45. Gillani et al. How quantum is the advantage? A fair benchmark and attribution audit of QML for network intrusion detection. arXiv:2608.18155v1, 2026. Grade C, abstract. "Tuned classical models (Random Forest, XGBoost) match or exceed the quantum models."
46. Rahman, Shojaee-Mend, Hatamikia. Multimodal connectome fusion via cross-attention for autism spectrum disorder classification using graph learning. arXiv:2603.15168v1, 2026. Grade C, abstract. Leave-site-out average cross-site accuracy 82.0%.

[CALC] Simulations and closed-form calculations in `findings/confirmation-stats-calc.py`, output in `findings/calc-out.txt`.
