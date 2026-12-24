# Inkling TP performance wiki

[**#257** · Graph padding](https://github.com/InferMatrixLab/vllm-rlt/pull/257) · [**#292** · Async TP execution](https://github.com/InferMatrixLab/vllm-rlt/pull/292) · [**#293** · FULL prefill and warmup](https://github.com/InferMatrixLab/vllm-rlt/pull/293) · [**Draft #294** · Inkling scheduling](https://github.com/InferMatrixLab/vllm-rlt/pull/294)

**[Read the maintainer briefing](MERGE-REVIEW.md) · [中文合入汇报](MERGE-REVIEW.zh-CN.md)**

On two H100s, 32 concurrent long prompts went from **193 to 431 output tokens/s** with the three TP changes, then **510** with the scheduling change. For a shrinking batch, #257 alone raised throughput by **68.4%** in a separate comparison. The trade-off to review first is how long a newly arrived short prompt can wait under #294.

| What do you want to check? | Evidence |
|---|---|
| How did #292 at `2bd0eb4` perform on its own? | [H100 TP2 ABBA](profiles/pr292-2bd0eb4/README.md) · [Per-pair results](profiles/pr292-2bd0eb4/PR292-paired.png) · [CPU/GPU timeline](profiles/pr292-2bd0eb4/out/timeline.png) |
| Does #257 address the review, including exact hits, multi-rank failures and DP2? | [Ten review threads mapped to code](reports/257-REVIEW.md) |
| What does each PR add over its control? | [#257](profiles/PROFILE-257.md) · [#292](profiles/PROFILE-292.md) · [#293](profiles/PROFILE-293.md) · [#294 over the combined stack](PR4-PROFILING.md) |
| How much of native vLLM performance do users get? | [W1–W7 for all three builds](reports/W1-W7.md) · [126 measured windows](reports/data/w-windows.csv) |
| What needs an explicit setting? | [Defaults and controls](MERGE-REVIEW.md#what-changes-for-an-existing-server) · [Exact experiment setup](tools/pr4/README.md) |
| What remains open? | [Queueing cost](QUALIFICATION.md#fairness-when-a-long-queue-forms) · [Output repeatability](QUALIFICATION.md#output-behavior-and-evidence-limits) · [CI and PR status](reports/STATUS.md) |

**Review order.** #292 and #293 each build on #257. The latter two can be reviewed independently on that base. Draft #294 applies directly to the Plugin2 base. Where old figures or paths say PR1, PR2, PR3 and PR4, these identify the work that became #257, #292, #293 and #294 respectively. Historical builds and results keep their original identities.

## Study 03 · W1–W7 and the scheduling decision

**F and G2 each cleared all 70 performance checks against native vLLM.** F combines #257, #292 and #293 with explicit graph capacities and striped replies. G2 adds [#294 with running-first and lookahead](PR4-LOCAL.md). The largest gain came on W4, where 32 long prompts could run concurrently. G2 raised output rate by **18.37%** over F and reduced TTFT P95 by **22.00%**.

| Two H100 SXMs, TP2 | A · native vLLM | F · three TP changes | G2 · F + running-first and lookahead |
|---|---:|---:|---:|
| W cases clearing all five 95% checks | Reference | 14/14 | 14/14 |
| W output rate as a share of native | 100% | 104.0–240.2% | 104.3–268.7% |
| W4 output tok/s | 192.6 | 430.9 | 510.0 |
| Tight backlog, short TTFT P95 | Unmeasured | 434 ms | 2,251 ms |
| Tight backlog, long E2E P95 | Unmeasured | 2,782 ms | 2,341 ms |

**The default is a separate decision.** Prioritizing admitted work helped long requests finish sooner in all twelve queue scenarios. Short requests waited longer for their first token in ten. In a backlog of eleven long prompts, reversing service order confirmed the short-request penalty. G1, which overlaps the first Decode Prelude and retains the existing ordering, was the better starting point for short-request latency.

**Single-request follow-up.** On the same TP2 configuration, G2 shortened the median gap between the first two streamed tokens from **8.66 to 5.15 ms** for W1 and **8.88 to 5.19 ms** for W3. Later intervals changed little. [See the paired CPU/GPU timelines, both ranks and unprofiled results](PR4-PROFILING.md).

**Output agreement.** Across W1–W7, the native vLLM service produced different complete outputs in 1,451/3,144 comparisons between rounds (46.15%). F and G2 differed in 1,559/3,144 comparisons between builds in the same round (49.59%). ShareGPT accounted for 1,404 of those differences. These are exact-match comparisons. The [repeatability analysis](QUALIFICATION.md#output-behavior-and-evidence-limits) explains the two denominators and the 20 positions where F and G2 each repeated their answer but disagreed with each other.

[**Results, trade-offs and limitations**](QUALIFICATION.md) · [Policy and compatibility](PR4-LOCAL.md) · [Interactive dashboard](charts/pr4/study-03.html) · [Data](data/pr4/README.md) · [Reproduce](tools/pr4/README.md)

![Fixed-depth W1 to W7 comparison with the new native reference](charts/pr4/en/native.png)

Study 03 used a fresh native run and a newly frozen public ShareGPT sample. It recorded 330 measured windows and 12,156 successful requests. The dashboard includes all three windows behind each median. Download the HTML file and open it locally. It includes English and Chinese views.

## Earlier studies · 01 and 02

The following figures retain their original services, request plans and revisions. D and E here predate the submitted executor and prefill configuration changes. Use the [matched head comparisons](profiles/README.md) for the current defaults. The earlier 40 checks and the new 70 checks cover different workloads.

**F cleared the 95% native reference on all 40 primary measurements across eight serving workloads. G3 did too.** The reversed run repeated 25 of those measurements and both cleared all 25. F combines the first three changes. G3 already includes F and adds the shared-prefill scheduling policy. Their output rates reached **106.0–154.8%** and **106.5–160.1%** of native vLLM, respectively, in the main run.

**Where it still hurts.** Variable C8 ITL P95 was 19.60 ms on native, 23.80 ms on F and 23.63 ms on G3. In the separate 11-long-request backlog with tight KV, G3 increased throughput over F by 17.8% while short prompts waited another 1.94 seconds for their first token. The [short-input probes and streaming gaps](LIMITATIONS.md) and [queue experiments](FAIRNESS.md) are reported separately.

[**Explore both studies**](charts/studies.html) · [All joint values](JOINT.md) · [All retest values](RETEST.md) · [Individual effects](#individual-effects) · [Combined results](#combined-results) · [Native comparison](#native-comparison) · [Methods](METHODS.md) · [TP4](#four-gpu-check)

![Two studies side by side, using the original main native service as a common reference](charts/06-both-studies.png)

*Download the [offline dashboard](charts/studies.html) with GitHub’s **Download raw file** button and open it locally. English and Chinese views include rates, TTFT, TPOT, ITL, E2E, short and long prompts, and the first eight tokens. Click a value to see the three underlying windows. The [original dashboard](charts/tp2.html) also isolates incremental gains.*

## Two H100 campaigns

Both studies used two H100 SXMs, TP2, Inkling-2 Mini VarLoop, BF16, three full Core passes and the same request manifest. Times below refer to the start of each archive in UTC+8. Each comparison uses the median of three formal windows per service. Warmups are separate. The studies have different controls.

| Study | Arms | Service starts | Warmups | Measured windows | Requests | Output tokens | Failed |
|---|---|---:|---:|---:|---:|---:|---:|
| [01 · Dec 19, 19:01](data/tp2/windows.csv) | A through G3, selected restarts and tight KV | 18 | 163 | 489 | 11,940 | 293,028 | 0 |
| [02 · Dec 20, 05:46](data/retest/windows.csv) | F and G1, both orders at both budgets | 8 | 68 | 204 | 4,500 | 113,988 | 0 |

**Study 02 did not rerun native vLLM.** Its absolute numbers and F → G1 deltas are new. All native percentages for that study use the archived A at the corresponding block budget for orientation. Study 01 uses a separate native reference per order in its own tables. No medians pool the two campaigns. [Measurement rules and RFC coverage](METHODS.md#rfc-coverage)

## What to review

| Arm | Revision | What changes | Compare with |
|---|---|---|---|
| A | [Native vLLM](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49) | Native scheduler, model runner and graph policy | Reference |
| B | [Plugin2](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411) | Unmodified upstream with the same RLT capture sizes | Starting point |
| C | [PR1 · #257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) | Common TP graph inventory for FULL decode and PIECEWISE prefill | [B → C](https://github.com/NEMOyota/vllm-rlt/compare/7a4070d43eb2a33b59989cc3f2e19ed1438bb411...15e856083a5952c9cbca0e66646557e9f2a2dfec) |
| D | C + #292 prototype | Combined MP call, Core input reuse and distributed non-sampling replies | [C → D](https://github.com/NEMOyota/vllm-rlt/compare/15e856083a5952c9cbca0e66646557e9f2a2dfec...7d8f5339b3092c14da10ccce09799575cb9fc7ca) |
| E | C + #293 prototype | Capacity-based FULL prefill, Auto selection and layout-aware warmup | [C → E](https://github.com/NEMOyota/vllm-rlt/compare/15e856083a5952c9cbca0e66646557e9f2a2dfec...0c4ee3f83557b5af683f3cac7361b336fb691139) |
| **F** | **#257 + #292 + #293** | **The three changes under review together** | B for cumulative gain, A for native performance |
| G1 / G2 / G3 | Earlier #294 prototypes | First-decode lookahead, running-first or shared admission on top of F | [F → G](#scheduling-experiments) |


Both #292 and #293 start from #257. D and E test those two branches separately. F excludes all #294 scheduling changes. G1 adds lookahead, G2 adds running-first to lookahead, and G3 adds bounded sharing to G2.

These are **measured configurations**. The earlier H100 builds in Studies 01 and 02 used #257 at `15e8560`, the #292 implementation at `7d8f533` with explicit reply rotation, and the #293 implementation at `0c4ee3f` with configured FULL prefill capacities. The #292 and #293 heads subsequently changed their configuration paths. The charts do not predict out-of-the-box performance. [Builds and flags](METHODS.md#builds)

## Individual effects

| Change | Main benefit on TP2 | Trade-off in the same comparison |
|---|---|---|
| **#257 over B** | Variable C8 rose from 399.06 to 632.88 tok/s (**+58.6%**). Mixed C8 gained **122.6%**. Both arms captured 160 graphs per rank. | C1 4096/128 fell from 119.79 to 116.17 tok/s (**−3.0%**). C1 128/128 TTFT P50 moved only 0.04 ms. |
| **#292 over C** | C1 128/128 rose from 140.40 to 182.12 tok/s (**+29.7%**). C1 1024/512 gained **29.8%**. | Dynamic C128 fell from 3,321.98 to 2,747.50 tok/s (**−17.3%**). All three windows are retained. |
| **#293 over C** | C1 128/128 TTFT fell from 30.13 to 23.42 ms at P50 (**−22.3%**) and from 30.77 to 24.25 ms at P95 (**−21.2%**). | Variable C8 ITL P95 rose from 20.55 to 25.18 ms. Graph count grew from 160 to 185 per rank. |

![Within-stack comparisons. Each column names its own control.](charts/01-independent.png)

The first three columns isolate each **PR configuration**. The next two add PR2 or PR3 to the other sibling. The final columns compare each scheduling experiment with F. Positive values indicate improvement. The effects do not add across columns. [Individual comparisons](data/tp2/independent.csv) · [Sibling interactions](data/tp2/incremental.csv)

## Combined results

**F was faster than B on all eight main throughput workloads below.** The gain ranged from **19.6%** on a long prefill to **201.2%** on Dynamic C64. Different workloads have different output budgets. Each row stands on its own.

| Workload | Native A | Plugin2 B | PR1 C | PR1+2 D | PR1+3 E | All three F | F vs B | F vs A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 · 128/128 | 173.49 | 138.74 | 140.40 | 182.12 | 144.05 | 183.86 | +32.5% | +6.0% |
| Fixed C8 | 451.59 | 419.14 | 611.34 | 622.93 | 603.93 | 625.50 | +49.2% | +38.5% |
| Variable C8 | 511.58 | 399.06 | 632.88 | 661.47 | 630.20 | 655.43 | +64.2% | +28.1% |
| C1 · 4096/128 | 104.80 | 119.79 | 116.17 | 144.33 | 117.71 | 143.27 | +19.6% | +36.7% |
| C1 · 1024/512 | 169.57 | 141.15 | 142.54 | 184.96 | 142.49 | 184.71 | +30.9% | +8.9% |
| Mixed C8 | 192.56 | 120.64 | 268.50 | 296.07 | 262.52 | 298.09 | +147.1% | +54.8% |
| Dynamic C64 | 1,730.19 | 813.80 | 2,314.39 | 2,424.82 | 2,412.66 | 2,451.04 | +201.2% | +41.7% |
| Dynamic C128 | 2,333.73 | 1,257.65 | 3,321.98 | 2,747.50 | 3,170.08 | 3,185.73 | +153.3% | +36.5% |

All rates are output tokens/s. PR1 alone had the best Dynamic C128 result among B–F. Adding PR2 and PR3 improved the C1 workloads while giving back some of that peak.

![Cumulative throughput and latency improvements over Plugin2 for each branch](charts/02-cumulative.png)

[All medians and ITL coverage](data/tp2/cells.csv) · [Cumulative effects](data/tp2/cumulative.csv) · [Memory snapshots](data/tp2/gpu-memory.csv)

## Native comparison

A shows measured native values. Throughput uses candidate / native and latency uses native / candidate. A score of **100%** means parity. Each of the eight main workloads has five primary measures from [RFC #236 §4.4](https://github.com/InferMatrixLab/vllm-rlt/issues/236) — output throughput, TTFT P50/P95 and TPOT P50/P95. ITL, E2E and P99 are supplementary. The workload matrix is local. Only one of the RFC's 14 configurations matches exactly.

| Arm | Main results ≥95% | Lowest score | Where | Reverse ≥95% |
|---|---:|---:|---|---:|
| B · Plugin2 | 16/40 | 36.7% | Dynamic C64 TPOT P50 | — |
| C · #257 | 30/40 | 78.5% | C1 128/128 TPOT P95 | — |
| D · C + #292 | 38/40 | 85.5% | C1 128/128 TTFT P50 | — |
| E · C + #293 | 32/40 | 79.1% | C1 128/128 TPOT P95 | — |
| **F · All three** | **40/40** | **104.0%** | C1 128/128 TTFT P50 | **25/25** |
| G1 · Lookahead | 20/20 | 101.7% | C1 128/128 TTFT P50 | — |
| G2 · Running-first | 40/40 | 98.0% | C1 128/128 TTFT P95 | 25/25 |
| **G3 · Shared prefill** | **40/40** | **105.1%** | C1 128/128 TTFT P50 | **25/25** |

G1 covered four of the eight serving workloads in Study 01. Dashes mark missing measurements. See the [40-row main chart](charts/05-five-metrics.png), [25-row restart chart](charts/14-reverse-gates.png), [counts and minima](data/comparison/scope.csv) and [ITL and E2E chart](charts/12-tail.png).

![Nine configurations compared on the same workload. Native values are absolute, all other columns show percent of native.](charts/03-native.png)

| Metric | Main native → F | Reverse native → F | Main score | Reverse score |
|---|---:|---:|---:|---:|
| C1 128/128 tok/s | 173.49 → 183.86 | 173.58 → 183.66 | 106.0% | 105.8% |
| C1 128/128 TTFT P50 (ms) | 24.42 → 23.48 | 23.91 → 23.43 | 104.0% | 102.1% |
| Variable C8 tok/s | 511.58 → 655.43 | 513.56 → 655.14 | 128.1% | 127.6% |
| Variable C8 TPOT P95 (ms) | 14.70 → 10.53 | 13.43 → 10.65 | 139.6% | 126.1% |
| Variable C8 ITL P95 (ms) | 19.60 → 23.80 | 19.12 → 23.91 | 82.3% | 80.0% |
| Mixed C8 tok/s | 192.56 → 298.09 | 193.92 → 302.29 | 154.8% | 155.9% |
| Dynamic C128 tok/s | 2,333.73 → 3,185.73 | 2,634.57 → 3,189.40 | 136.5% | 121.1% |

<details>
<summary>Reverse order after independent restarts</summary>

![Reverse execution order, with only the configurations that were restarted](charts/04-reverse.png)

Only G3, G2, F and A were restarted for this comparison. There is no reverse measurement of B, C, D or E. These windows are separate from the main medians.

</details>

[Native ratios](data/tp2/vs-native.csv) · [Main and reverse pairs](data/tp2/reverse-check.csv)

## Lookahead retest

Study 02 ran F → G1, then G1 → F with fresh processes. **First-gap P95 improved in 72/78 eligible short-request window pairs.** It fell by 47–49% on fixed and variable C8 in both orders. Time to token 8 improved in 64/78 pairs. Mixed C8 short TTFT worsened in both orders. [Full comparisons](RETEST.md) · [First eight tokens](charts/13-pair-early.png) · [Historical native scores](charts/15-pair-gates.png)

| Output tok/s | Historical A | F forward | G1 forward | G1 vs F | F reverse | G1 reverse | G1 vs F |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 · 128/128 | 173.49 | 183.18 | 184.31 | +0.61% | 183.14 | 183.78 | +0.35% |
| Fixed C8 | 451.59 | 582.39 | 652.08 | +11.97% | 637.34 | 644.16 | +1.07% |
| Variable C8 | 511.58 | 648.17 | 662.27 | +2.18% | 645.52 | 664.26 | +2.90% |
| C1 · 4096/128 | 104.80 | 144.15 | 144.94 | +0.55% | 144.82 | 145.10 | +0.20% |
| C1 · 1024/512 | 169.57 | 183.93 | 183.83 | −0.06% | 185.00 | 184.78 | −0.12% |
| Mixed C8 | 192.56 | 297.68 | 300.41 | +0.92% | 303.57 | 298.90 | −1.54% |
| Dynamic C64 | 1,730.19 | 2,386.32 | 2,464.12 | +3.26% | 2,447.89 | 2,544.12 | +3.93% |
| Dynamic C128 | 2,333.73 | 3,085.97 | 3,246.14 | +5.19% | 3,242.49 | 3,431.73 | +5.84% |

![Retest absolute performance in both orders. Only the columns labelled G1 vs F measure the effect within this study.](charts/07-lookahead.png)

## Scheduling experiments

**[Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294)** now proposes G2 by default on eligible Inkling deployments. G1 starts the first decode step sooner and keeps the old admission order. G2 and G3 also change how requests compete. These older measurements use prototype revisions. See the [submitted policy and new queue comparisons](QUALIFICATION.md#fairness-when-a-long-queue-forms).

For the short request arriving 370 ms into the staggered trace, G3 reduced median TTFT versus G2 from **457 to 281 ms** in main and **453 to 278 ms** in reverse. It also brought token 8 forward. At half the KV budget, the same request waited longer. The [fairness analysis](FAIRNESS.md) includes every arrival, the 11-long-request backlog, long-request completion times and the [2,532 client timing records](data/comparison/queue-timings.csv).

![Scheduling costs and benefits with native, F, G1, G2 and G3](charts/08-fairness.png)

## Limitations

- [**Streaming and short prompts**](LIMITATIONS.md) covers every below-reference overall result for F and G3 on the eight main workloads. The 65- and 72-token probes are listed separately. Their TTFT P50 missed the reference in both orders.
- In Study 02, Mixed C8 short TTFT P95 went from 189 to 370 ms and 180 to 264 ms with G1. [The cohort comparison](FAIRNESS.md) separates the effect on short prompts from aggregate gains.
- The two studies used fixed KV blocks. Memory readings cover the whole GPU. [All 26 service records](data/comparison/resources.csv) include startup, effective capacity, graph count when available, sampled utilization and memory.
- Zero failed requests means transport and length checks completed. Some free-generation sequences differed. See [generation consistency, missing tests and shutdown warnings](LIMITATIONS.md#4-what-the-studies-do-not-establish).

[All score calculations](data/comparison/attainment.csv) · [Scores under 95% across all scopes](data/comparison/below-95.csv) · [ITL coverage](data/comparison/coverage.csv) · [Scheduling deltas](data/comparison/scheduling.csv) · [Methods and verification](METHODS.md)

## Four-GPU check

A separate H100 TP4 study tested **#257 only**, with a smaller graph inventory. These results should not be extrapolated from the TP2 stack.

| Output tok/s | Upstream sparse | PR1 sparse | Upstream dense | Native | PR1 / dense | PR1 / native |
|---|---:|---:|---:|---:|---:|---:|
| Mixed C8 | 87.0 | 158.3 | 162.5 | 211.2 | 97.4% | 74.9% |
| Dynamic C64 | 695.8 | 1,698.3 | 1,856.6 | 2,308.4 | 91.5% | 73.6% |
| Dynamic C128 | 741.9 | 2,119.3 | 2,337.8 | 2,620.1 | 90.7% | 80.9% |

PR1 retained **90.7–97.4%** of dense throughput with **55 vs 655** operation graphs per rank. Each GPU used 880 MiB less total memory at readiness than the dense control. Mixed C8 TTFT P50 rose from 434 to 623 ms versus upstream sparse. For Dynamic C128, native provided only 26/384 eligible ITL requests versus 384/384 for PR1. That difference prevents a clean ITL comparison.

All seven TP4 checks passed. The geometry-matched subset agreed on 89 requests, 2,136 tokens and 2,136 selected-token logprobs. [Checks](data/padding/correctness.json) · [TP4 medians](data/padding/tp4-comparison.csv) · [All windows](data/padding/windows.csv) · [Resource readings](data/padding/resources.csv)

---

[Experiment design, validation and reproduction](METHODS.md) · [Version manifest](data/tp2/revisions.json) · [Official RFC #238](https://github.com/InferMatrixLab/vllm-rlt/issues/238)
