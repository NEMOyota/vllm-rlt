# Inkling TP performance wiki

**Three changes, three different effects.** Shared graph padding recovered throughput as batches changed size. The async executor and Core input reuse helped single-stream generation. Optional FULL prefill and layout-aware warmup reduced time to first token on 128-token prompts.

[Individual effects](#individual-effects) · [Combined results](#combined-results) · [Native comparison](#native-comparison) · [Limitations](#limitations) · [TP4](#four-gpu-check) · [Methods and data](METHODS.md)

On **two H100 SXMs**, the combined configuration produced **298.09 output tokens/s** on Mixed C8, up from **120.64** on Plugin2 and **192.56** on native vLLM. In a fresh service with the order reversed, the combined result was **302.29** against **193.92** on native. **Variable C8 still had longer tail gaps between tokens.** The two shortest input probes also missed the 95% reference in both orders.

The main comparison uses Inkling-2 Mini VarLoop, BF16, TP2, three passes, async scheduling and 3,072 KV blocks. Each value is the median of three measured windows in one service after warmup. The reversed runs used fresh processes and shared disk caches. See [all 489 windows](data/tp2/windows.csv) or [download the bilingual interactive charts](charts/tp2.html) with **Download raw file** and open the HTML locally. Select a cell to see the individual windows.

## What to review

| Arm | Revision | What changes | Compare with |
|---|---|---|---|
| A | [Native vLLM](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49) | Native scheduler, model runner and graph policy | Reference |
| B | [Plugin2](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411) | Unmodified upstream with the same RLT capture sizes | Starting point |
| C | [PR1 · #257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) | Common TP graph inventory for FULL decode and PIECEWISE prefill | [B → C](https://github.com/NEMOyota/vllm-rlt/compare/7a4070d43eb2a33b59989cc3f2e19ed1438bb411...15e856083a5952c9cbca0e66646557e9f2a2dfec) |
| D | PR1 + PR2 | Combined MP call, Core input reuse and distributed non-sampling replies | [C → D](https://github.com/NEMOyota/vllm-rlt/compare/15e856083a5952c9cbca0e66646557e9f2a2dfec...7d8f5339b3092c14da10ccce09799575cb9fc7ca) |
| E | PR1 + PR3 | Capacity-based FULL prefill, Auto selection and layout-aware warmup | [C → E](https://github.com/NEMOyota/vllm-rlt/compare/15e856083a5952c9cbca0e66646557e9f2a2dfec...0c4ee3f83557b5af683f3cac7361b336fb691139) |
| **F** | **PR1 + PR2 + PR3** | **The three changes under review together** | B for cumulative gain, A for native performance |
| G1 / G2 / G3 | Separate scheduling experiments | First-decode lookahead, running-first or shared admission on top of F | [F → G](#scheduling-experiments) |

PR2 and PR3 both start from PR1. Neither depends on the other. The charts use PR1–3 as series labels. Only PR1 maps to an existing PR number here. G1–G3 are exploratory and contribute **none** of the gains reported for F.

## Individual effects

| Change | Main benefit on TP2 | Trade-off in the same comparison |
|---|---|---|
| **PR1 over B** | Variable C8 rose from 399.06 to 632.88 tok/s (**+58.6%**). Mixed C8 gained **122.6%**. Both arms captured 160 graphs per rank. | C1 4096/128 fell from 119.79 to 116.17 tok/s (**−3.0%**). C1 128/128 TTFT P50 moved only 0.04 ms. |
| **PR2 over C** | C1 128/128 rose from 140.40 to 182.12 tok/s (**+29.7%**). C1 1024/512 gained **29.8%**. | Dynamic C128 fell from 3,321.98 to 2,747.50 tok/s (**−17.3%**). All three windows are retained. |
| **PR3 over C** | C1 128/128 TTFT fell from 30.13 to 23.42 ms at P50 (**−22.3%**) and from 30.77 to 24.25 ms at P95 (**−21.2%**). | Variable C8 ITL P95 rose from 20.55 to 25.18 ms. Graph count grew from 160 to 185 per rank. |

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

Read the **F** column for the three PRs together. Throughput uses candidate divided by native. Latency uses native divided by candidate. A score of **100%** means parity. **95%** is a study reference, not a claim of full RFC acceptance.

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

## Limitations

- **Short input boundaries.** In separate C1 probes with four output tokens, 65-token prompts had TTFT P50 of 26.37 ms on F and 22.44 ms on native. At 72 tokens the values were 25.68 and 22.36 ms. The corresponding native scores were **85.1% and 87.1%** in the main run and **84.4% and 86.4%** in reverse. These probes remain in the CSVs and are separate from the charts.
- **Streaming.** On variable C8, TPOT P95 improved from 14.70 to 10.53 ms against native, while ITL P95 grew from 19.60 to 23.80 ms. TPOT averages intervals within each request. ITL measures individual client-visible gaps. No variable C8 request was excluded for merged events. The ITL gap persisted after reversing the order.
- **Dynamic C128 in D.** The three windows reached **2,748, 3,433 and 927 tok/s**. In the last window, 127 of 128 requests saw a gap above 500 ms. Two periods of client-wide silence overlapped relative-attention and combine cache writes. Shared caches, launch order and clock uncertainty prevent attributing the slowdown to a single cause. [Gap measurements](data/tp2/gaps.csv) · [Compilation events](data/tp2/jit-overlap.csv)
- **Free generation.** In the main run F differed from native on **49 of 1,032 sequences**, including 48 dynamic requests and one long-first arrival case. Native also varied across its own repetitions. The available evidence does not explain every difference. [Pairwise audit and outstanding checks](METHODS.md#output-comparisons)
- **Resources.** C and E both had 13,919 usable KV tokens. E used 62 MiB more per GPU after measurement. This is total device memory use. The fixed-block run cannot establish a gain in KV capacity under a fixed memory budget.
- **Evidence still needed.** The benchmark was unprofiled. A paired CPU, runtime and GPU timeline is still needed for C1 attribution. There was no real NCCL fault injection. The [CPU CI failure](METHODS.md#cpu-regression) is tracked separately from the GPU results.

## Four-GPU check

A separate H100 TP4 study tested **PR1 only**, with a smaller graph inventory. These results should not be extrapolated from the TP2 stack.

| Output tok/s | Upstream sparse | PR1 sparse | Upstream dense | Native | PR1 / dense | PR1 / native |
|---|---:|---:|---:|---:|---:|---:|
| Mixed C8 | 87.0 | 158.3 | 162.5 | 211.2 | 97.4% | 74.9% |
| Dynamic C64 | 695.8 | 1,698.3 | 1,856.6 | 2,308.4 | 91.5% | 73.6% |
| Dynamic C128 | 741.9 | 2,119.3 | 2,337.8 | 2,620.1 | 90.7% | 80.9% |

PR1 retained **90.7–97.4%** of dense throughput with **55 vs 655** operation graphs per rank. Each GPU used 880 MiB less total memory at readiness than the dense control. Mixed C8 TTFT P50 rose from 434 to 623 ms versus upstream sparse. For Dynamic C128, native provided only 26/384 eligible ITL requests versus 384/384 for PR1. That difference prevents a clean ITL comparison.

All seven TP4 checks passed. The geometry-matched subset agreed on 89 requests, 2,136 tokens and 2,136 selected-token logprobs. [Checks](data/padding/correctness.json) · [TP4 medians](data/padding/tp4-comparison.csv) · [All windows](data/padding/windows.csv) · [Resource readings](data/padding/resources.csv)

## Scheduling experiments

These optional policies add first-decode lookahead (G1), running-first admission with lookahead (G2), or shared prefill admission with lookahead (G3) to F. All three remain outside the submitted feature branches.

| Arm | Staggered short TTFT P95 | First gap P95 | Arrival to token 8 P95 | Tight KV short TTFT P95 | Tight KV tok/s |
|---|---:|---:|---:|---:|---:|
| Native | 1,715.6 | 7.5 | 1,770.0 | 6,004.6 | 41.5 |
| F | 138.3 | 47.9 | 340.5 | 277.0 | 91.1 |
| G1 · Lookahead | 135.8 | 23.8 | 323.9 | 422.5 | 101.4 |
| G2 · RF+D | 414.4 | 6.8 | 462.7 | 2,193.9 | 108.5 |
| G3 · SN+D | 255.4 | 22.9 | 415.6 | 2,218.7 | 107.4 |

Latencies are in ms. The last two columns use a separate 1,536-block run with eleven long requests and five short ones. G2 delivered the shortest first gap in the staggered run, but delayed admission. Under tight KV it gained 19% throughput over F while short TTFT P95 grew nearly eightfold. Each percentile is measured independently. [Scheduling deltas](data/tp2/pr4.csv) · [Early-token measurements](data/tp2/early.csv)

---

[Experiment design, validation and reproduction](METHODS.md) · [Version manifest](data/tp2/revisions.json) · [Official RFC #238](https://github.com/InferMatrixLab/vllm-rlt/issues/238)
