# Ascend prefix cache experimental evidence

This archive accompanies the Ouro-1.4B prefix cache PR. It contains the Phase 2 fixed-cohort results on Ascend 910B3 and 910B4, the earlier optimization comparisons and the later numerical investigations. Each machine ran 127 jobs. The historical scope verdict is **FAIL on both machines**. Individual worker and pair results are preserved.

| PR section | Start here |
| --- | --- |
| 6. Test plan | [Hardware, weights and W1–W5 configurations](manifests/environment.md) · [Pinned code and runtime tree identities](manifests/revisions.md) |
| 7. Test results | [Seven category verdicts](functional/categories.csv) · [Performance tables](performance/performance-appendix.md) · [Numerical results](numerical/numerical-summary.md) · [Regression and final NPU runs](regression/regression-summary.md) |
| 7.3.4. Profiling | [910B3 W3 before/after timelines and operator tables](performance/profiling/w3-b3/results/report.md) · [Capture manifest](performance/profiling/w3-b3/results/manifest.json) |
| 8. Independent optimizations | [Per-study revisions, workloads, outcomes and missing records](optimizations/incremental-optimization-results.md) |
| 9. Known numerical limits | [Control experiments, replays and unresolved cases](diagnostics/investigation-summary.md) |
| Audit a number | [Field and file index](manifests/evidence-index.md) · [Individual worker records](manifests/worker-index.csv) · [Checksums](manifests/SHA256SUMS) |

[Compact Section 7 for the PR](section-7-summary.md)

## Results at a glance

| Acceptance level | 910B3 | 910B4 |
| --- | --- | --- |
| Workers | 122 PASS, 2 DIAGNOSTIC, 2 FAIL, 1 SKIP | Same |
| Original performance pairs meeting all formal criteria | 36/48 | 28/48 |
| Supplementary B/D equal-output pairs | 10/12 | 10/12 |
| Numerical matrix, complete case/seed pairs equal | 1184/1200 | 1182/1200 |
| Two-turn dialogues, all three arms equal | 9/11 | 9/11 |
| Final PR tree, targeted NPU regressions | [29/29 passed](regression/final-npu/910B3/summary.json) | [29/29 passed](regression/final-npu/910B4/summary.json) |

A is upstream with cache off. B is the candidate with cache off. C starts cold with caching enabled. D starts with a prepared prefix. On W4 the same 5280 blocks held five requests with the cache off and fifteen with it on. Supplementary B/D matched every output in four rounds per machine. Including the primer, throughput increased 67.94% on B3 and 79.90% on B4, while target TPOT P50 rose 55.69% and 54.62%. W1 inclusive throughput fell 3.80% and 1.04%. All W2 B/D rounds diverged. All original B4 W4 pairs remain diagnostic. [All ranges including regressions](performance/performance-ranges.md)

For the dialogue study, A/B/C instead mean cache off, prompt-only reuse and generated-page reuse on the candidate. Evidence from operator replay applies to the sampled shapes and devices. [Outstanding evidence](manifests/gaps.md)

Use GitHub's file permalink when citing an individual table. The data branch has independent history from the PR code.
