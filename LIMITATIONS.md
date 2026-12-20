# H100 TP2 · where the stack still falls short

[Current submissions](reports/STATUS.md) · [W1–W7](reports/W1-W7.md) · [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294)

> **Limitations of Studies 01 and 02.** See [Study 03](QUALIFICATION.md) for a new native control, the full fixed-depth W1–W7 matrix and the [standalone #294 checks](PR4-LOCAL.md). The numbers below remain tied to the original builds and services.

[Wiki](README.md) · [Full joint tables](JOINT.md) · [F/G1 retest](RETEST.md) · [Fairness](FAIRNESS.md) · [All scores below 95%](data/comparison/below-95.csv)

**On the eight serving workloads in Study 01, all overall results below 95% for F and G3 were ITL measurements.** This statement covers the 14 overall metrics per workload, including requests/s, E2E and P99s. It excludes boundary probes, individual short/long cohorts and arrival traces. Those reveal additional costs.

## 1. Token gaps

These are **all** the Study 01 main serving rows where F or G3 fell below 95% on an overall measure. Times are ms. A lower interval is better. Parentheses give native divided by candidate.

| Workload | ITL | Native | F | G3 |
|---|---|---:|---:|---:|
| C1 · 128/128 | P99 | 6.03 | 6.58 (91.7%) | 5.89 (102.3%) |
| Fixed C8 | P95 | 20.20 | 21.12 (95.7%) | 23.57 (85.7%) |
| Variable C8 | P95 | 19.60 | 23.80 (82.3%) | 23.63 (82.9%) |
| C1 · 4096/128 | P99 | 6.04 | 7.13 (84.7%) | 6.02 (100.3%) |
| Dynamic C64 | P50 | 8.85 | 10.27 (86.1%) | 10.66 (82.9%) |
| Dynamic C128 | P50 | 8.03 | 9.62 (83.5%) | 12.37 (64.9%) |

- **Variable C8.** The finding survived the restart. Reverse P95 was 19.12 ms native, 23.91 ms F and 23.16 ms G3. No request in this workload had merged token events. In the main run G3 reduced TPOT P95 from 14.70 to 10.01 ms and ITL P99 from 72.61 to 26.32 ms. The P95 gap worsened. These values describe different parts of the interval distribution.
- **Fixed C8.** Reverse ITL P95 was 21.93 ms native, 21.31 ms F and 23.38 ms G3. F remained above the reference. G3 reached 93.8%.
- **Dynamic C128.** The median gap grew in both orders. Reverse P50 was 5.68 ms native, 12.51 ms F and 10.34 ms G3. In the main run G3 still cut E2E P95 from 1,032.67 to 688.35 ms. The measurements cannot determine which pass or kernel accounts for the change.

![ITL and end-to-end latency at the three recorded percentiles](charts/12-tail.png)

TPOT averages the time from first to last token for each request before computing percentiles across requests. ITL pools eligible individual client-visible intervals in each window. Client timestamps include streaming and parsing delays. The reader excluded requests with any merged token event from ITL, without interpolating token times. Four requests were excluded in Study 01 and nine in Study 02. This includes one of the 24 G3 C1 128/128 streams. Other overall measures include those requests. [Coverage and sample counts](data/comparison/coverage.csv)

## 2. The two short-input probes

The manifest contains 65- and 72-token prompts with four output tokens. These target the 64-token FULL boundary. We keep them outside the eight-workload overview and publish all their measurements. They are separate from the C1 128/128 workload.

| Prompt | Study 01 order | Native TTFT P50 | F | G3 | F score | G3 score |
|---|---|---:|---:|---:|---:|---:|
| 65 | Main | 22.44 | 26.37 | 26.67 | 85.1% | 84.1% |
| 65 | Reverse | 22.03 | 26.10 | 26.58 | 84.4% | 82.9% |
| 72 | Main | 22.36 | 25.68 | 25.91 | 87.1% | 86.3% |
| 72 | Reverse | 22.02 | 25.50 | 26.05 | 86.4% | 84.5% |

In Study 02 the 65-token probe took 27.31 → 26.73 ms for F → G1 and 26.28 → 26.84 ms in reverse. The 72-token probe took 26.80 → 26.44 ms and 25.57 → 26.12 ms. Neither probe has a fresh native measurement. The G1 lookahead targets work after prefill, so these comparisons provide no evidence of a consistent TTFT fix.

## 3. Incremental trade-offs hidden by a native-only view

| Comparison | Observation | Interpretation |
|---|---|---|
| #257 vs Plugin2 | C1 4096/128 throughput −3.0%. | The main gains occur on changing batch widths. |
| #292 with rotation vs #257 | Dynamic C128 throughput −17.3%. | Only the bundle was measured. [Long gaps](data/tp2/gaps.csv) and [compile times](data/tp2/jit-overlap.csv) do not establish a cause. |
| #293 with capacities vs #257 | Variable C8 ITL P95 rose from 20.55 to 25.18 ms. 25 more graphs per rank and 62 MiB more total memory per GPU after measurement. | Auto and warmup ran together. The sample gives no isolated cost for either feature. |
| G3 vs F | Short TTFT P95 in the tight backlog rose from 277 to 2,219 ms despite higher throughput. | [Sharing helped only some queues.](FAIRNESS.md) |
| G1 vs F, Study 02 | Mixed C8 short TTFT P95 increased by 181 ms and 84 ms across orders. Time to token 8 increased by 6.6% and 4.0%. | Inspect short and long prompts separately. Each window had only three short requests. |
| G1 vs F, Study 02 | Variable C8 ITL P95 rose 13.5% forward and fell 1.3% in reverse. Fixed C8 improved 12.7% forward and worsened 8.9% in reverse. | Faster first gaps did not guarantee better stream-wide P95. |

Two G1 short streams on the reverse Dynamic C128 run had early intervals above 250 ms. [Early counts](data/retest/early.csv) and [matched samples](data/retest/early-common.csv) distinguish the first gap from the next six.

## 4. What the studies do not establish

**Generation.** All requests completed within their length budgets. In Study 01 main, 49/1,032 F sequences and 39/1,032 G3 sequences differed from A. G1's original 0/339 excluded the two dynamic loads. In Study 02, 92/2,250 F/G1 pairs differed, including 90 on Dynamic C64/C128. F differed from itself across restarts on 52/1,125 pairs and G1 on 44/1,125. For the 192 dynamic inputs, none had two distinct outputs that were each stable over all six runs of their respective arm. Geometry and history were not fixed during free generation. Numerical equivalence and root cause remain open. [Joint audit](data/tp2/token-audit.csv) · [Retest pairs](data/retest/generation-paired.csv) · [Restarts](data/retest/generation-restart.csv) · [Six repeats](data/retest/dynamic-six-per-arm.csv)

**Coverage.** Only one of the 14 requested [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236) workload configurations matched the workload dimensions exactly. The [methods](METHODS.md#rfc-coverage) list the differences. The second study included F and G1 only. Its baseline for direct gains is F. Even the 40/40 historical comparisons in this retest do not count as a new native qualification.

**Measurement.** Three windows share a service. Fresh services share disk caches. The first service pays additional startup costs. CPU/GPU attribution needs paired timelines. Short windows sometimes have no GPU sample. Total device memory is distinct from graph allocation. Fixed KV blocks cannot establish capacity under a fixed memory budget.

**Lifecycle.** Each service exited with status zero, but shutdown logs contained cleanup warnings. No measured service reported new preemptions. Neither campaign exercised actual NCCL failure recovery or provided a starvation bound. The [archived CPU CI issue](METHODS.md#cpu-regression) is a separate result.
