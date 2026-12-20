# Study 03 · Inkling scheduling on two H100s

[English briefing](MERGE-REVIEW.md) · [中文汇报](MERGE-REVIEW.zh-CN.md) · [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) · [Review heads](reports/STATUS.md)

[Performance wiki](README.md) · [Standalone #294 checks](PR4-LOCAL.md) · [All measurements](data/pr4/README.md) · [Reproduce](tools/pr4/README.md) · [Downloadable dashboard](charts/pr4/study-03.html)

**Both F and G2 cleared all 70 performance checks against the native vLLM run.** F already passed without #294. The clearest additional benefit of #294 was serving multiple long prompts at the same time. On W4, G2 raised throughput from **430.9 to 510.0 output tokens/s** and cut P95 time to first token from **8.67 to 6.76 seconds** relative to F.

**The default in Draft #294 has a queueing cost.** Under a tight KV budget with eleven long requests ahead of five short ones, G2 increased short TTFT P95 from 434 to 2,251 ms. Reversing service order reproduced the penalty. I would offer G2 for throughput-focused deployments and use G1 as the first comparison for interactive traffic. The tested candidate still selects G2 on eligible servers. The default deserves a separate decision before merge.

Each W row represents three measured windows on one service. Download the HTML dashboard using GitHub’s **Download raw file** button. It runs locally in English or Chinese. Select a colored cell to see the underlying windows.

| What to compare | What it measures |
|---|---|
| A → F | Native vLLM against the combined [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257), [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) and [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) configuration |
| A → G2 | The full configured stack against the same native service |
| F → G2 | The contribution of #294 to that stack |
| F → G1 → G2 → G3 | Incremental effects of first Decode lookahead, running-first ordering and optional shared admission on three C8 workloads and six arrival patterns |
| [Plugin2 → standalone #294](PR4-LOCAL.md) | Compatibility and small speed checks without the other three optimizations, on RTX 3080 |

## Fixed-depth results

All 14 cases used two H100 SXMs, TP2, BF16, three Core passes, the same Inkling-2 Mini VarLoop checkpoint and 3,072 KV blocks. We compared each candidate's median output tokens/s to native and native median latency to the candidate. Each service recorded the latency quantiles per window. We then took the median of its three P50s or P95s. Every check needs a ratio of at least 95%. A case passes only when all five checks pass.

![W1 to W7 throughput, TTFT and TPOT relative to native](charts/pr4/en/native.png)

| Lowest score among 14 cases | Output rate | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | All five passed |
|---|---:|---:|---:|---:|---:|---:|
| F / native | 103.99% | 117.13% | 116.77% | 102.40% | 100.23% | 14/14 |
| G2 / native | 104.33% | 116.39% | 115.19% | 102.95% | 100.70% | 14/14 |

The narrowest margin for F was W1 with one active request and 64 completions, on TPOT P95. For G2 it was W3 with the same concurrency and count, also on TPOT P95. In the 42 individual same-numbered rounds, three F and two G2 TPOT P95 scores fell below 95%. All remain visible in the [per-round columns](data/pr4/rfc236.csv). A passing median does not guarantee the same result on every run.

[Native measurements](charts/pr4/en/native-baseline.png) · [All medians and ranges](data/pr4/medians.csv) · [Every primary check](data/pr4/rfc236.csv) · [All 330 windows](data/pr4/windows.csv)

<a id="what-happens-when-pr4-is-added-to-f"></a>

### What happens when #294 is added to F?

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

## First Decode at concurrency one

A [separate F/G2 comparison](PR4-PROFILING.md) repeated W1 and W3 at concurrency 1 with eight requests per window. It added 12 timing windows and eight diagnostic requests, each traced on two ranks. The original study totals and native comparisons above are unchanged.

| First gap, client P50 | F | G2 | Change | Complete pairs | Output tok/s change |
|---|---:|---:|---:|---:|---:|
| W1 · 128/128 | 8.66 ms | 5.15 ms | −40.56% | 24/24 | +1.30% |
| W3 · 4,096/128 | 8.88 ms | 5.19 ms | −41.61% | 23/24 | +1.45% |

All 47 complete pairs had a shorter first interval. All 96 requests count toward the speed results. In both profiling modes, G2 submitted the first Decode Prelude with the sample pending. Core 0 waited for commit. At concurrency one, running-first has no other request to order. Lookahead explains the earlier submission, while the observed TTFT changes remain unattributed.

[W1 handoff](charts/pr4/c1/W1-handoff.png) · [W3 handoff](charts/pr4/c1/W3-handoff.png) · [Full comparison and limitations](PR4-PROFILING.md#why-the-timings-stay-separate) · [Follow-up data](data/pr4/c1/README.md)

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

**What does 1,559 mean?** F and G2 produced different complete text or output lengths in **1,559 of 3,144 matched pairs (49.59%)**. When the same native vLLM service repeated the workload, **1,451 of 3,144 round pairs (46.15%)** differed. A single changed character counts as a difference even if the two answers mean the same thing. Neither comparison scores answer quality.

Here A is native vLLM. F runs Plugin2 with #257, #292 and #293. G2 adds first decode lookahead and running-first scheduling to F. All three used the same frozen input order, seed 0, temperature 0 and BF16 on two H100s.

![Within-service and cross-service differences for the full study, W1–W5 and ShareGPT](charts/pr4/en/output-agreement.svg)

### How the pairs were formed

The [126 W1–W7 windows](data/pr4/windows.csv) cover 1,048 workload and request positions per round per service. Each position is defined by its workload, concurrency, request count and zero-based index. The same prompt can occur in multiple cases.

- **Within a service**, compare rounds 1–2, 1–3 and 2–3 for each position. This measures repeatability under the same serving configuration.
- **Across services**, compare the same position in the same numbered round. This measures agreement between two configurations.
- Both produce 1,048 × 3 pairs. They reuse responses and ask different questions. Subtracting the two rates cannot estimate how many differences #294 caused.

| Workload | Pairs | Native, repeated | F, repeated | G2, repeated | F vs G2 |
|---|---:|---:|---:|---:|---:|
| W1 · 128/128, serial | 216 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| W2 · 128/128, C32 | 192 | 48 (25.00%) | 54 (28.13%) | 31 (16.15%) | 55 (28.65%) |
| W3 · 4,096/128, C1–C16 | 336 | 15 (4.46%) | 35 (10.42%) | 10 (2.98%) | 31 (9.23%) |
| W4 · 4,096/128, C32 | 192 | 15 (7.81%) | 45 (23.44%) | 10 (5.21%) | 38 (19.79%) |
| W5 · 1,024/512, C8 | 288 | 15 (5.21%) | 41 (14.24%) | 14 (4.86%) | 31 (10.76%) |
| W6 · ShareGPT, C8 | 960 | 649 (67.60%) | 609 (63.44%) | 505 (52.60%) | 695 (72.40%) |
| W7 · ShareGPT, C32 | 960 | 709 (73.85%) | 720 (75.00%) | 527 (54.90%) | 709 (73.85%) |
| **All cases** | 3,144 | 1,451 (46.15%) | 1,504 (47.84%) | 1,097 (34.89%) | 1,559 (49.59%) |

**ShareGPT accounts for 1,404 of the 1,559 differences (90.06%).** W6 and W7 use the same 256 prompts and also test their first 64. This weighting reflects the benchmark design. W5 also generates 512 tokens, yet its disagreement rate is 10.76%. Length alone cannot explain the pattern.

<details>
<summary>All cross-service counts, length changes and per-case sources</summary>

| Compared services | Different text or length | Different lengths | Differences on W6/W7 |
|---|---:|---:|---:|
| A and F | 1,628 / 3,144 | 44 | 1,451 / 1,920 |
| A and G2 | 1,383 / 3,144 | 41 | 1,274 / 1,920 |
| F and G2 | 1,559 / 3,144 | 37 | 1,404 / 1,920 |

All 1,559 F/G2 pairs differed in text. Of those, 37 also differed in length. W1–W5 required exact output counts. W6 and W7 allowed EOS and capped generation at 512 tokens. F and G2 generated 974,987 and 975,111 tokens on W6/W7 respectively. Individual requests could still do different amounts of work.

![Cross-service differences for all 14 cases](charts/pr4/en/outputs.png)

[All 14 cases and subtotals](data/pr4/output-context.csv) · [Within-service rounds](data/pr4/repeatability.csv) · [Across services](data/pr4/paired-stability.csv) · [Individual mismatches](data/pr4/differences.csv)

</details>

### What changed with concurrency?

**All 432 serial pairs matched** between F and G2. All three services also reproduced their serial outputs across rounds. To check what happened at higher concurrency, we compared cases **within each service** whose [ordered prompt and token fingerprints](tools/pr4/plans/community-inputs.json), output cap and EOS policy matched. Each cell counts differences across the three matched rounds.

| Same input plan | Pairs per service | Native | F | G2 |
|---|---:|---:|---:|---:|
| W1 → W2 · C1 to C32, 64 prompts | 192 | 70 | 70 | 72 |
| W3 · C1 to C4, 8 prompts | 24 | 12 | 9 | 12 |
| W3 → W4 · C1 to C32, 64 prompts | 192 | 39 | 50 | 38 |
| W6 → W7 · C8 to C32, 64 prompts | 192 | 149 | 150 | 145 |
| W6 → W7 · C8 to C32, 256 prompts | 768 | 610 | 623 | 615 |

Even native vLLM produced different completions in 70/192 pairs when concurrency changed from 1 to 32 on the same 64 short prompts. These were separate windows. Actual batch membership, request timing and physical layout could all change. [Per-round counts](data/pr4/same-input-concurrency.csv)

### Where did the text diverge?

Among the 1,404 different ShareGPT pairs, the median shared prefix was **269 Unicode characters**. Only four pairs differed at the first character. One later change can alter subsequent autoregressive generation and make a whole answer count as different.

<details>
<summary>ShareGPT differences by prefix length</summary>

| First characters compared | Pairs already different | Share of all 1,920 pairs |
|---:|---:|---:|
| 1 | 4 | 0.21% |
| 32 | 142 | 7.40% |
| 64 | 247 | 12.86% |
| 128 | 429 | 22.34% |
| 256 | 681 | 35.47% |
| 512 | 984 | 51.25% |
| 1,024 | 1,226 | 63.85% |
| Complete output | 1,404 | 73.13% |

The denominator stays at 1,920. At each cutoff we compare the strings up to that many Unicode code points, including any earlier end of text. The [per-pair prefix counts](data/pr4/output-prefixes.csv) cannot locate the first differing model token. The W client saved generated text and output lengths.

</details>

The separate C8 and queue clients saved token IDs, which matched on all 216 and 465 paired requests respectively for each [custom policy comparison](data/pr4/output-summary.csv). These workloads have different output budgets and arrival patterns.

### Which differences remain open?

Across the 1,048 positions, outputs varied between rounds at 547 positions on native vLLM, 577 on F and 444 on G2. **1,499 of the 1,559 mismatched pairs** came from positions where F or G2 varied across its own three rounds. That overlap alone cannot tell us why a particular pair differed.

F and G2 each repeated their own result at 433 positions. At **20 of those 433** they consistently disagreed with each other, accounting for the other 60 pairs. Eighteen positions came from ShareGPT. Native also repeated its output at eight of the 20, matching G2 in all eight. Across the full set, all three services independently repeated their outputs at 406 positions. Of those, 396 matched across all three, eight matched only between native and G2, and two matched only between F and G2. This subset was selected for repeatability, so those eight matches cannot establish a quality advantage. [Twenty positions for replay](data/pr4/repeat-differences.csv) · [All three services](data/pr4/three-arm-repeatability.csv)

**Interpretation.** The pattern is consistent with sensitivity to batch composition. With greedy decoding, a small numerical change can alter the winning token when two logits are close. Each service then conditions the rest of its answer on a different history. We did not record stepwise logits or hold token history and physical batch geometry fixed. The data cannot identify a responsible operator, establish numerical equivalence or rule out a scheduler state error. The next diagnostic would replay the 20 positions with a common token history, compare logits at the first differing step and check KV, Short Conv state and sampling receipt order.

[Data definitions](data/pr4/README.md#repeatability) · [Recompute from the published tables or original runs](tools/pr4/README.md#4-regenerate-tables-and-the-dashboard)

## Measurement and reproduction

All 330 formal windows completed. All 12,156 requests succeeded and produced 3,782,484 output tokens. Thirteen services ran timed windows with profiling off. Eight additional services ran 48 instrumented scenarios. The [G2 trace](data/pr4/profile-traces.csv) for one separate 128/8 request had 40 graph launches and 7,990 kernel events per device. That original trace lacked a matching control. The [follow-up](PR4-PROFILING.md) pairs F and G2 in both profiler modes.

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

- **Builds.** [Pinned vLLM](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49), model revision `657b53b`, combined F `61466c5` and G `48cb5a0`. The [source bundle](tools/pr4/series.bundle) reconstructs the H100 builds and [standalone #294](https://github.com/NEMOyota/vllm-rlt/commit/e309a490f697d219b2816109aed00c31d75864a1). The [launcher](tools/pr4/h100/series.py) records both source and actual arguments.
- **Execution.** Native A used the upstream MP executor and graph policy. All RLT arms explicitly selected the striped executor, C+72 graph configuration, FULL Prefill capacities and JIT warmup. G2 used the omitted policy key. G1 and G3 used explicit overrides. The H100 comparison isolates the added scheduling change on this stack. Only the RTX 3080 check measures the patch alone on Plugin2.
- **Order.** One native service ran first. F and G2 used separate services and ran the custom cases before W1–W7. All W windows received eight warmup requests. There was no fresh restart for each W repetition. Cache history and service order limit fine-grained claims, especially for sub-percent effects.
- **Data.** [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236) defines the fixed-depth cases. [RFC #238](https://github.com/InferMatrixLab/vllm-rlt/issues/238) describes the TP work. The [new ShareGPT sample](tools/pr4/inputs/ShareGPT-W67-Inkling/provenance.json) has 64 and 256 unique prompts in order, reused for all three arms. Its input tokens were checked with the pinned vLLM sampler. This is a fresh comparison, with no claim to reproduce the unavailable historical corpus.
- **Intervals.** W ITL follows the native client's event stream. Custom ITL and early-token metrics exclude any request with a multi-token event. No intervals were interpolated. The [measurement guide](data/pr4/README.md) covers denominators and the [timing cross-check](data/pr4/timing-crosscheck.csv). Both describe client-visible time.
- **Evidence.** [Service metadata](data/pr4/resources.csv) · [Device observations](data/pr4/devices.csv) · [Verifier](data/pr4/verification.json) · [Inputs, scripts and reconstruction](tools/pr4/README.md) · [CPU and RTX 3080](PR4-LOCAL.md)
