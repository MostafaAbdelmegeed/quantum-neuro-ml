# Study documentation

The study ran in three stages, and each has a protocol and a results note. The [results report](overnight-results.md) covers the cross-site benchmark and its follow-ups, the [confirmation results](confirmation-results.md) cover the locked models on held-out sites, and the [hardware results](hardware-results.md) cover the locked quantum kernel on IBM Quantum. The [reproduction guide](reproduction.md) gives the commands for the frozen experiments.

| Topic | Documents |
|---|---|
| Study design | [Research protocol](research-protocol.md), [cohort policy](cohort-policy.md), [follow-up protocol](follow-up-protocol.md) |
| Data | [Data card](data-card.md), [cohort audit](cohort-audit.md), [data-use and citation notes](data-use.md) |
| Classical reference | [Methods and reproduction](classical-baselines.md), [initial results](classical-results.md) |
| Learned representations | [Graph protocol](graph-protocol.md), [edge co-variation protocol](covariation-protocol.md) |
| Trainable quantum readouts | [PCA readouts](variational-protocol.md), [graph readouts](graph-variational-protocol.md) |
| Sensitivity and verification | [Seed protocol](seed-sensitivity-protocol.md), [stability review](stability-review.md), [artifact audit](results/artifact-audit.json) |
| Public results | [Complete report](overnight-results.md), [sanitized aggregate](results/aggregate.json), [figures](figures/) and the scripts that draw them in [`scripts/`](../scripts/) |
| Held-out confirmation | [Frozen protocol](confirmation-protocol.md), [results](confirmation-results.md), [literature review](../research/2026-11-27-confirmation-study/report.md), [lock](results/confirmation-lock.json), [result](results/confirmation-result.json) and [audit](results/confirmation-audit.json) receipts |
| IBM Quantum hardware run | [Frozen protocol](hardware-protocol.md), [results](hardware-results.md), [dry-run predictions](results/hardware-dry-run-analysis.json), [pilot](results/hardware-pilot.json), [run](results/hardware-run.json), [analysis](results/hardware-analysis.json) and [noiseless reference](results/hardware-noiseless-reference.json) receipts |
| External validation | [ABIDE II readiness](external-validation-readiness.md) |
| Research history | [Project log](project-log.md), [quantum software decision](quantum-stack.md), [connectivity smoke test](smoke-test.md), [follow-on project comparison](quantum-portfolio-research.md) |

Participant-level inputs and predictions remain in ignored local directories. The public audit checks those local artifacts and exports aggregate verification results. Its presence does not mean the repository redistributes the underlying cohort.

The separate [quantum generative learning project](https://github.com/MostafaAbdelmegeed/quantum-generative-learning) is a companion study with synthetic distributions and Qiskit circuits.
