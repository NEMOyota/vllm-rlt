# Study 03 · Inkling scheduling on two H100s

[Performance wiki](README.md) · [Standalone PR4 checks](PR4-LOCAL.md) · [All measurements](data/pr4/README.md) · [Reproduce](tools/pr4/README.md) · [Downloadable dashboard](charts/pr4/study-03.html)

**Both F and G2 cleared all 70 performance checks against the native vLLM run.** F already passed without PR4. The clearest additional benefit of PR4 was serving multiple long prompts at the same time. On W4, G2 raised throughput from **430.9 to 510.0 output tokens/s** and cut P95 time to first token from **8.67 to 6.76 seconds** relative to F.

**The proposed default has a queueing cost.** Under a tight KV budget with eleven long requests ahead of five short ones, G2 increased short TTFT P95 from 434 to 2,251 ms. Reversing service order reproduced the penalty. I would offer G2 for throughput-focused deployments and use G1 as the first comparison for interactive traffic. The tested candidate still selects G2 on eligible servers. The default deserves a separate decision before merge.

Each W row represents three measured windows on one service. Download the HTML dashboard using GitHub’s **Download raw file** button. It runs locally in English or Chinese. Select a colored cell to see the underlying windows.

| What to compare | What it measures |
|---|---|
| A → F | Native vLLM against the combined [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257), [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) and [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) configuration |
| A → G2 | The full configured stack against the same native service |
| F → G2 | The contribution of PR4 to that stack |
| F → G1 → G2 → G3 | Incremental effects of first Decode lookahead, running-first ordering and optional shared admission on three C8 workloads and six arrival patterns |
| [Plugin2 → standalone PR4](PR4-LOCAL.md) | Compatibility and small speed checks without the other three optimizations, on RTX 3080 |

## Fixed-depth results

All 14 cases used two H100 SXMs, TP2, BF16, three Core passes, the same Inkling-2 Mini VarLoop checkpoint and 3,072 KV blocks. We compared each candidate's median output tokens/s to native and native median latency to the candidate. Each service recorded the latency quantiles per window. We then took the median of its three P50s or P95s. Every check needs a ratio of at least 95%. A case passes only when all five checks pass.

![W1 to W7 throughput, TTFT and TPOT relative to native](charts/pr4/en/native.png)

| Lowest score among 14 cases | Output rate | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | All five passed |
|---|---:|---:|---:|---:|---:|---:|
| F / native | 103.99% | 117.13% | 116.77% | 102.40% | 100.23% | 14/14 |
| G2 / native | 104.33% | 116.39% | 115.19% | 102.95% | 100.70% | 14/14 |

The narrowest margin for F was W1 with one active request and 64 completions, on TPOT P95. For G2 it was W3 with the same concurrency and count, also on TPOT P95. In the 42 individual same-numbered rounds, three F and two G2 TPOT P95 scores fell below 95%. All remain visible in the [per-round columns](data/pr4/rfc236.csv). A passing median does not guarantee the same result on every run.

[Native measurements](charts/pr4/en/native-baseline.png) · [All medians and ranges](data/pr4/medians.csv) · [Every primary check](data/pr4/rfc236.csv) · [All 330 windows](data/pr4/windows.csv)

### What happens when PR4 is added to F?

![G2 versus F by workload and metric](charts/pr4/en/delta.png)

**High concurrency with long prompts.** On W3 at concurrency 16 and W4 at concurrency 32, all three G2 throughput windows exceeded all three F windows in the same case. W4 used 4,096 input tokens and 128 generated tokens on each of 64 requests. F produced 431.0, 430.9 and 425.8 tok/s. G2 produced 508.3, 510.0 and 512.3 tok/s.

**Low concurrency.** At W1, concurrency 1 with 64 requests, output moved from 179.5 to 179.6 tok/s. A 0.05% difference on one start per arm gives little reason to prefer a scheduling policy for that case.

**Costs.** Four cases had higher TTFT P95 with G2. On W6 with 64 requests, TTFT P95 rose from 140.84 to 153.73 ms (+9.15%). On W3 at concurrency 4, TTFT P50 fell 25.76%, but TPOT P50 rose 10.39% and TPOT P95 rose 3.25%. ITL P95 increased in eight cases. It uses client-visible intervals and is reported separately from the five primary metrics.

| G2 compared with F | Cases improved | Individual round pairs improved | Median change across cases | Range of changes |
|---|---:|---:|---:|---:|
| Output tokens/s | 14/14 | 38/42 | +1.31% | +0.05% to +18.37% |
| TTFT P50 | 12/14 | 34/42 | −24.43% | −48.71% to +0.64% |
| TTFT P95 | 10/14 | 27/42 | −2.03% | −22.00% to +9.15% |
| TPOT P50 | 10/14 | 29/42 | −0.74% | −5.33% to +10.39% |
| TPOT P95 | 12/14 | 34/42 | −1.80% | −10.14% to +3.25% |
| ITL P95 | 6/14 | 20/42 | +0.75% | −43.29% to +2.57% |
| E2E P95 | 10/14 | 30/42 | −1.66% | −18.01% to +4.62% |

Here each case contributes one relative change, computed as G2 / F − 1. Lower latency is better. We use this summary to describe the distribution of results. It is not a pooled rate, a weighted average or a confidence interval.

## C8 policy comparison

![Three C8 loads with each policy and incremental effect](charts/pr4/en/c8.png)

G1 had the highest output rate on fixed and variable C8, reaching 642.1 and 671.2 tok/s. G2 reached 627.2 and 664.8 tok/s, respectively. Relative to F, G2 gained 0.7% and 5.1% there. Fixed C8 ITL P95 rose from 24.08 to 24.49 ms.

Mixed C8 showed a different effect. The output rate barely changed, from 301.5 to 303.9 tok/s for F → G2. TPOT P95 fell from 36.45 through 30.70 to 24.49 ms for F → G1 → G2. G3 took that to 23.79 ms. Its slightly lower TPOT did not make it the fastest arm by throughput.

The fixed and variable C8 cases use 32 requests each with a 16-token output budget. Mixed C8 releases eight requests together. These shorter tests are separate from the native W protocol. [Workload definitions and measurement rules](data/pr4/README.md) · [All contrasts](data/pr4/contrasts.csv)

## Fairness when a long queue forms

A system can return the second token sooner after the first and still keep the user waiting much longer. The 1,536-block backlog made the distinction visible. Eleven long prompts arrived first. Five short prompts followed, all within 60 ms. Each generated 16 tokens.

| Short request, P95 in ms | F | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| Request to first token | 433.89 | 430.99 | 2,250.72 | 2,266.18 |
| Token one to token two | 74.64 | 35.89 | 21.80 | 23.88 |
| Request to token eight | 646.17 | 619.27 | 2,306.26 | 2,320.78 |
| Request to completion | 840.08 | 807.37 | 2,364.68 | 2,380.62 |
| ITL | 53.06 | 45.19 | 9.35 | 9.34 |

With G2, the long requests completed sooner at P95 (2,782 → 2,341 ms) and throughput rose from 90.59 to 105.92 tok/s. The short requests waited about **1.82 seconds longer** for their first token. G1 kept the original queue order and delivered a shorter first gap than F. G3 did little for this queue.

### Did the original backlog penalty repeat?

| TP2, 1,536 blocks | F | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| 01, original | 277.00 | 422.47 | 2,193.87 | 2,218.69 |
| 02, new services | 339.40 | 261.62 | — | — |
| 02, reverse | 340.79 | 268.05 | — | — |
| 03, new services | 433.89 | 430.99 | 2,250.72 | 2,266.18 |
| 03, reverse | 349.80 | 429.79 | 2,319.49 | 2,340.77 |

Each cell is the median short TTFT P95 in ms for one service. The [historical inputs](data/pr4/retests.csv) match by request manifest. The older studies have different commits. Study 03 used fresh reverse-order services in the order G3, G2, G1, F. We kept every run and did not combine samples between orders.

**Yes.** The penalty was 5.19× in the primary order and 6.63× in reverse. In all six G2 windows short TTFT P95 exceeded 2,190 ms. In all six F windows it stayed below 445 ms. G1 also had a cost in reverse order, rising to 430 ms versus F at 350 ms. Reversing the order supports a repeatable G2 trade-off. It does not identify the cause by itself.

![Short TTFT and long completion times under both KV budgets](charts/pr4/en/fair.png)

### Which policy helped which users?

For this comparison we count the six primary traffic patterns at both budgets once each. The reverse-order services above are independent checks.

| Improvement over F | G1 | G2 | G3 |
|---|---:|---:|---:|
| Lower short TTFT P95 | 11/12 | 2/12 | 4/12 |
| Shorter gap from token one to two, P95 | 10/10 available | 12/12 | 12/12 |
| Lower short time to eight tokens, P95 | 9/10 available | 7/12 | 6/12 |
| Lower short E2E P95 | 11/12 | 8/12 | 5/12 |
| Lower long E2E P95 | 11/12 | 12/12 | 12/12 |

- **New short arrivals.** At 3,072 blocks with staggered arrivals, short TTFT P95 rose from 153.0 ms for F to 413.9 ms for G2. Sharing recovered some of that wait at 270.1 ms. Under the smaller budget, the corresponding values were 125.1, 427.7 and 444.0 ms. G3 helped short TTFT in five of twelve comparisons to G2, but increased long E2E P95 in all twelve.
- **Continually replenished long requests.** At 1,536 blocks, G2 cut long E2E P95 from 2,080 to 1,425 ms while short TTFT P95 rose from 178 to 905 ms. G1 reached 155 ms for short TTFT P95 and 2,034 ms for long E2E P95.
- **Requests already decoding.** G2 was most helpful to both cohorts here. At 1,536 blocks short TTFT P95 fell from 44.0 to 40.2 ms, and long E2E P95 fell from 1,453 to 1,149 ms. With G1, one window in each primary budget had no unmerged short-request stream. We have kept those windows for throughput and TTFT. We left their three-window early-token medians blank.

![First output gap and time to eight tokens for short requests](charts/pr4/en/flow.png)

[All request timings](data/pr4/request-timings.csv) · [Merged-event counts and sample coverage](data/pr4/medians.csv) · [Long and short cohorts](data/pr4/windows.csv)

### Why the queue matters

The instrumented runs exposed two different notions of fairness. G2 honored earlier arrivals. Across the 132 requests per policy, 18 in F and 20 in G1 saw at least one later arrival admitted ahead of them. None did in G2 or G3. That ordering kept several short prompts behind a long queue, even after they had waited many scheduling decisions.

| Separate observer run, tight backlog | F | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| Short admission wait P95, ms | 250.9 | 377.4 | 2,207.2 | 2,149.0 |
| Most nonempty dispatches before admission, one short request | 52 | 80 | 432 | 432 |
| Short request × dispatch pairs limited by KV or slots at entry | 30 | 85 | 0 | 0 |
| Pairs eligible at entry that continued to wait | 122 | 210 | 2,144 | 2,145 |
| Of those, pairs on a Prelude dispatch | 31 | 57 | 427 | 427 |
| Of those, pairs on a Prelude that admitted nobody | 14 | 33 | 375 | 375 |

**The aging rule deserves particular attention.** G2 selected admitted work with a waiting competitor 501 times. G3 did so 493 times. The additional running-first sort changed the order in zero observed ready views. G2 also removes aging priority for unadmitted requests and skips promotion when all ready work is at entry. In a [separate CPU experiment](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue), using those aging rules alone reproduced the G2 schedule in 18/18 tests. Changing the sort alone left the short probe's admission time unchanged in all 18. This isolates a cause in the CPU replay. The H100 observer measured the resulting queue behavior under live arrivals.

First Decode lookahead fired on 100/132 G1, 129/132 G2 and 132/132 G3 requests. G3 shared the Prefill budget on eleven dispatches. Eight were at 3,072 blocks and three at 1,536. None of the three tight-budget hits occurred in the backlog. This explains why enabling sharing provided little protection in the hardest case.

![Actual scheduler decisions and physical forwards](charts/pr4/en/scheduler.png)

The observer records when the scheduler sees a request and when the allocator first admits it. It classifies waiting at the start of each nonempty decision. Even when a request fits in a snapshot, a preceding allocation can still consume the available space. An eligible snapshot is not proof of a missed feasible pack. See [per-request opportunities](data/pr4/opportunities.csv), [cohort timing](data/pr4/cohort-waits.csv), [stage widths](data/pr4/stage-counts.csv) and [resource release checks](data/pr4/releases.csv).

**Equal useful work, fewer dispatches.** In each six-case audit, every arm executed 415,458 useful Core token visits. Effective width below includes Prefill, mixed and Decode Core spans. The chart's Decode column covers pure Decode forwards only.

| Audit, F → G2 | 3,072 KV blocks | 1,536 KV blocks |
|---|---:|---:|
| Useful spans per Core dispatch | 3.26 → 3.47 | 2.89 → 3.39 |
| Core dispatches | 1,577 → 1,461 | 1,773 → 1,497 |
| Padded Core token visits | 2,965 → 1,341 | 2,682 → 1,305 |
| Physical forwards per rank across all stages | 2,646 → 2,436 | 2,983 → 2,496 |
| Empty scheduling calls | 18 → 16 | 18 → 16 |

Both ranks agreed on every physical forward trace. All 528 requests released their pages with zero in-flight work and output placeholders. No first Decode Core ran before its sampling commit. The observers saw zero preemptions and zero readmissions. The [3080 checks](PR4-LOCAL.md#rtx-3080-correctness) exercised actual preemption and cancellation.

In the timed services the [preemption counter](data/pr4/metrics-deltas.csv) rose by three for each native W3 C16 and W4 C32 interval, or 18 in total. No RLT counter increased. The scrapes include warmup and may reflect delayed updates. This helps interpret the native comparison in these two cases, but cannot tell us how much time went to recomputation or explain the difference between F and G2.

The independent [CPU arrival test](PR4-LOCAL.md#can-older-work-still-progress-under-continuous-arrivals) saw every probe admitted even as the subsequent arrival stream grew. It also reproduced a longer wait behind eleven long prompts. No finite workload establishes a worst-case wait or a guarantee against starvation under unbounded demand.

## Output behavior and evidence limits

The custom C8 and fairness comparisons matched on every output ID, covering 216 and 465 paired requests respectively for each policy comparison. **Free generation in the W benchmarks often differed.** We compared the same input position in the same numbered round across services. Each combination has 3,144 pairs.

| Compared builds | Different text or output length | Different lengths | Pairs with differences on W6/W7 |
|---|---:|---:|---:|
| A and F | 1,628 | 44 | 1,451 / 1,920 |
| A and G2 | 1,383 | 41 | 1,274 / 1,920 |
| F and G2 | 1,559 | 37 | 1,404 / 1,920 |

On W1 all three arms matched. Over all 1,048 workload and input positions per arm, outputs varied from round to round at 547 positions on A, 577 on F and 444 on G2. Of 433 positions where both F and G2 individually repeated the same result three times, **20 produced different results between them**. Eighteen of those were ShareGPT cases. The runs did not force the same physical batches, replay a common token history or compare logits. The cause of the disagreement remains open. The total W6/W7 output counts for F and G2 were close, 974,987 and 975,111, but individual requests did different work.

**How did native behave at those positions?** At 406 of the 1,048 positions, all three builds repeated their own text and length across all three rounds. Of those, 396 matched across builds. At eight only native and G2 matched. At two only F and G2 matched. At the other 642 positions at least one build varied. Selecting the repeatable subset conditions on the output itself. Use these [examples](data/pr4/repeat-differences.csv) to locate cases for further study. They cannot estimate accuracy. [Counts by case](data/pr4/three-arm-repeatability.csv) · [Recompute](tools/pr4/align_output.py)

![Paired free-generation differences by case](charts/pr4/en/outputs.png)

W1–W5 required exact output counts. W6–W7 permitted EOS, so changed completions can also change the work performed. The W client stores generated text and length. The C8 and fairness client stores output token IDs. No claim of accuracy, identical logits or numerical equivalence follows from these timings. [Cross-arm comparisons](data/pr4/output-summary.csv) · [Differences within one service](data/pr4/repeatability.csv) · [Stable but distinct outputs](data/pr4/paired-stability.csv)

## Measurement and reproduction

All 330 formal windows completed. All 12,156 requests succeeded and produced 3,782,484 output tokens. Thirteen services ran timed windows with profiling off. Eight additional services ran 48 instrumented scenarios. The [G2 trace](data/pr4/profile-traces.csv) for one separate 128/8 request had 40 graph launches and 7,990 kernel events per device. It cannot explain elapsed time across a serving workload.

| Formal measurement | Arms | Windows | Requests |
|---|---|---:|---:|
| W1–W7, 14 cases | A, F, G2 | 126 | 9,432 |
| Fixed, variable and mixed C8 | F, G1, G2, G3 | 36 | 864 |
| Six queue scenarios, 3,072 blocks | F, G1, G2, G3 | 72 | 792 |
| Same six, 1,536 blocks | F, G1, G2, G3 | 72 | 792 |
| Backlog and active Decode in reverse order, 1,536 blocks | G3, G2, G1, F | 24 | 276 |

**Resource checks.** All main services reported 13,919 effective KV tokens. Tight services reported 6,959. Native counted 35 PIECEWISE and 19 FULL captures. RLT logged 185 graph entries per worker with a different counting unit. Only native reported separate graph memory (0.42 GiB). GPU memory peaks include the full process. The main A, F and G2 services logged seven, one and zero [JIT warnings](data/pr4/jit-log-counts.csv) respectively. These are whole-log warning counts on rank zero. Differences in launch order, cache state and workloads prevent attribution to a scheduler change.

**Streaming coverage.** On W workloads, 25 native, 144 F and four G2 requests had a reported interval count different from their output length minus one. W4 accounted for 141 of the 144 in F. Treat W4 ITL as event timing only. Four of the 2,724 custom requests had a multi-token event and were excluded from interval and early-token statistics. All four still count toward throughput and TTFT.

![Graph inventory, KV capacity and GPU measurements](charts/pr4/en/memory.png)

- **Builds.** [Pinned vLLM](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49), model revision `657b53b`, combined F `61466c5` and G `48cb5a0`. The [source bundle](tools/pr4/series.bundle) reconstructs the H100 builds and [standalone PR4](https://github.com/NEMOyota/vllm-rlt/commit/e309a490f697d219b2816109aed00c31d75864a1). The [launcher](tools/pr4/h100/series.py) records both source and actual arguments.
- **Execution.** Native A used the upstream MP executor and graph policy. All RLT arms explicitly selected the striped executor, C+72 graph configuration, FULL Prefill capacities and JIT warmup. G2 used the omitted policy key. G1 and G3 used explicit overrides. The H100 comparison isolates the added scheduling change on this stack. Only the RTX 3080 check measures the patch alone on Plugin2.
- **Order.** One native service ran first. F and G2 used separate services and ran the custom cases before W1–W7. All W windows received eight warmup requests. There was no fresh restart for each W repetition. Cache history and service order limit fine-grained claims, especially for sub-percent effects.
- **Data.** [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236) defines the fixed-depth cases. [RFC #238](https://github.com/InferMatrixLab/vllm-rlt/issues/238) describes the TP work. The [new ShareGPT sample](tools/pr4/inputs/ShareGPT-W67-Inkling/provenance.json) has 64 and 256 unique prompts in order, reused for all three arms. Its input tokens were checked with the pinned vLLM sampler. This is a fresh comparison, with no claim to reproduce the unavailable historical corpus.
- **Intervals.** W ITL follows the native client's event stream. Custom ITL and early-token metrics exclude any request with a multi-token event. No intervals were interpolated. The [measurement guide](data/pr4/README.md) covers denominators and the [timing cross-check](data/pr4/timing-crosscheck.csv). Both describe client-visible time.
- **Evidence.** [Service metadata](data/pr4/resources.csv) · [Device observations](data/pr4/devices.csv) · [Verifier](data/pr4/verification.json) · [Inputs, scripts and reconstruction](tools/pr4/README.md) · [CPU and RTX 3080](PR4-LOCAL.md)
