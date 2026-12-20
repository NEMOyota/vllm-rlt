# #294 · What changed between the first two tokens?

[English briefing](MERGE-REVIEW.md) · [中文汇报](MERGE-REVIEW.zh-CN.md) · [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) · [Review heads](reports/STATUS.md)

[Performance wiki](README.md) · [Main H100 study](QUALIFICATION.md) · [Study data](data/pr4/c1/README.md) · [Reproduce](tools/pr4/c1/README.md)

**The clearest change was a shorter pause between the first two streamed tokens.** The median gap fell from 8.66 to 5.15 ms with a 128-token prompt and from 8.88 to 5.19 ms with a 4,096-token prompt. All 47 complete pairs improved. Delivery over the following 126 intervals was nearly unchanged. Overall throughput increased 1.30% and 1.45% in this run.

**F** runs Plugin2 with #257 (graph padding), #292 (async pass execution) and #293 (prefill graphs and warmup), with original scheduling. **G2** adds #294’s Inkling `running_first` policy, which enables first Decode lookahead and favors requests already running. The input was a single stream at a time, so there was no competing request to reorder. This experiment checks the lookahead path. The [separate scheduling and fairness study](QUALIFICATION.md#fairness-when-a-long-queue-forms) covers competition.

[Reproduction and versions](tools/pr4/c1/README.md) · [12 windows](data/pr4/c1/unprofiled.csv) · [Paired requests](data/pr4/c1/pairs.csv) · [Traces and checksums](data/pr4/c1/traces.csv) · [Downloadable trace excerpts](data/pr4/c1/README.md#timeline-downloads)

This is a separate F → G2 run on the W1 and W3 single-client cases with eight requests per window. The 12 additional windows leave the [330-window comparison](QUALIFICATION.md#measurement-and-reproduction) and its native baseline unchanged.

## Performance without profiling

![Client interval distributions and unprofiled measurements](charts/pr4/c1/client.png)

Both services used Inkling-2 Mini VarLoop, BF16 execution, TP2 and three Core passes. Each cell uses the median of three windows. Each window has eight warmups and eight measured requests. Rates are output tokens per second. All times are milliseconds. Relative change uses G2 / F − 1. [Ranges and deltas](data/pr4/c1/comparison.csv)

| Measure | W1 · 128/128 F → G2 | Change | W3 · 4096/128 F → G2 | Change |
|---|---:|---:|---:|---:|
| Output tok/s | 180.26 → 182.60 | +1.30% | 138.94 → 140.96 | +1.45% |
| TTFT P50 | 29.24 → 26.93 | −7.91% | 231.90 → 222.40 | −4.10% |
| TTFT P95 | 34.93 → 28.29 | −18.99% | 250.23 → 245.40 | −1.93% |
| TPOT P50 | 5.338 → 5.284 | −1.00% | 5.385 → 5.361 | −0.44% |
| TPOT P95 | 5.414 → 5.332 | −1.51% | 5.444 → 5.410 | −0.62% |
| ITL P95 | 6.049 → 5.783 | −4.40% | 5.902 → 5.813 | −1.50% |
| E2E P95 | 719.33 → 705.96 | −1.86% | 935.40 → 927.43 | −0.85% |

W1 throughput ranges overlap (F 179.17–181.55, G2 181.03–183.61). W3 ranges separate here (F 138.34–139.50, G2 140.48–141.75). W3 round 1 had **higher** G2 TTFT P95 (252.97 → 269.55), TPOT P95 (5.444 → 5.512) and E2E P95 (936.55 → 963.42). With just eight observations per window, tails are sensitive to individual requests.

The two main services started once each, F first. F took 250.61 s to become ready and G2 took 74.16 s on a host with warmed caches. Startup was outside all windows. There was no order reversal. The measured TTFT and throughput deltas remain descriptive, especially the W1 TTFT tail. The effect on the first delivery gap also appears in the [earlier run](data/pr4/c1/previous-components.csv), with W1 at 9.07 → 5.08 ms and W3 at 9.51 → 5.31 ms. The two runs are reported separately.

As a secondary check, the earlier n=64 windows give the same direction. W1 had 190 faster first gaps out of 191 usable pairs (8.98 → 5.10 ms median). W3 had 189 out of 192 (9.53 → 5.28 ms). These prompts repeat across rounds and can overlap with n=8. See [all four earlier cells](data/pr4/c1/earlier-delivery.csv) and the [earlier request-level records](data/pr4/c1/earlier-pairs.csv).

## What changed within a request

The unprofiled benchmark recorded 127 intervals for 95 of 96 streams. G2 W3 round 2, zero-based request index 6, had 126 intervals for 128 output tokens. We kept it in the benchmark and excluded its pair only from the component breakdown. No interval was split or interpolated. Client intervals include delivery and buffering.

| Matched observations | W1 F → G2 | W3 F → G2 |
|---|---:|---:|
| Complete pairs | 24 / 24 | 23 / 24 |
| First delivery gap, pooled P50 | 8.659 → 5.147 | 8.884 → 5.187 |
| First delivery gap, pooled P95 | 9.685 → 5.596 | 9.328 → 5.618 |
| Mean interval over the rest of the stream | 5.3136 → 5.3084 | 5.3728 → 5.3707 |
| Pairs with a faster first gap | 24 / 24 | 23 / 23 |
| Send to second delivery, pooled P50 | 38.27 → 32.19 | 242.90 → 228.38 |
| Pairs reaching the second output sooner after sending | 23 / 24 | 20 / 23 |
| Pairs with a faster mean remaining gap | 12 / 24 | 9 / 23 |

The first gap starts at the first streamed output. Time to the second output starts when the client sends the request and equals TTFT plus the first gap on each complete stream. G2 shortened the gap in 47/47 pairs and delivered the second output sooner after sending in 43/47. In the other four pairs, the increase in TTFT outweighed the shorter gap.

For the same paired subset, mean E2E fell 7.89 ms in W1 and 13.53 ms in W3. The mean first interval accounts arithmetically for 3.61 ms and 3.59 ms. TTFT accounts for another 3.62 ms and 9.67 ms, and the remaining intervals together for 0.66 ms and 0.27 ms. This arithmetic uses means and cannot explain the cause of the TTFT movement. [Components](data/pr4/c1/components.csv) · [All client observations](data/pr4/c1/client.csv)

All 96 measured requests completed with 12,288 output tokens in total. Generated text matched on 48/48 pairs keyed by workload, round and prompt index. These are eight synthetic prompts per shape replayed three times. There were 15 distinct generated strings across both shapes. The two first prompts generated the same repetitive text. Text agreement on this input set gives no assurance about general generation quality, token-level identity or concurrent batches.

## The scheduler transition

The [scheduler](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/vllm_rlt/core/scheduler.py#L319-L329) marks eligible final sampling Codas. The [async scheduler](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/vllm_rlt/core/async_scheduler.py#L43-L71) checks the last chunk, output placeholder, remaining output budget, preemption status and KV headroom. The first Decode Prelude can be queued while that sample is outstanding. The scheduler holds Core 0 until the matching token commits. The [frozen source trees](tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch) include the exact F and G2 code used for this test.

In both modes, each F Prelude saw **1 committed / 0 pending**. Each G2 Prelude saw **0 committed / 1 pending**. All eight first Core decisions saw **1 committed / 0 pending** and occurred after commit. There are eight engine decisions, each with a worker trace on both ranks. Only diagnostic services recorded these internal events. The formal services used the original, uninstrumented executor and scheduler.

### How to read the plots

The whole request panels align at client send. Zooms align at scheduler entry to consume the last Prefill sampling result. F appears above G2 at the same scale. Orange marks receipt handling. A negative time means work started before the scheduler consumed this receipt. This records scheduler consumption, with no measurement of when a message first reached the host. The arrow spans work **and** waiting, from the final Prefill Coda kernel end to the first Decode Core kernel start on rank 0.

| Ops-only, ms | W1 F → G2 | W3 F → G2 |
|---|---:|---:|
| Prelude submission relative to receipt | +1.420 → −14.321 | +1.476 → −5.950 |
| Token commit end relative to receipt | +0.050 → +0.057 | +0.028 → +0.032 |
| Core 0 submission relative to receipt | +3.808 → +0.203 | +1.622 → +0.090 |
| Core 0 submission after commit | 3.758 → 0.146 | 1.594 → 0.059 |
| Rank 0 Coda end to Core 0 start | 12.354 → 8.874 (−3.480) | 4.531 → 1.549 (−2.982) |
| Rank 1 Coda end to Core 0 start | 12.491 → 8.782 (−3.709) | 5.032 → 1.468 (−3.564) |

[Scheduler timestamps](data/pr4/c1/timeline.csv) · [Per-pass CPU, launch and device times](data/pr4/c1/passes.csv.gz) · [GPU boundary on each rank](data/pr4/c1/boundary.csv) · [Both modes, graph-specific timestamps](data/pr4/c1/handoff.csv)

### W1 · 128 input and 128 output tokens

![W1 complete request](charts/pr4/c1/W1-request.png)
![W1 first Decode](charts/pr4/c1/W1-handoff.png)

[Ops-only trace excerpt](data/pr4/c1/W1-ops-transition.json.gz) · [Full trace excerpt](data/pr4/c1/W1-full-transition.json.gz) · [Read the traces](data/pr4/c1/README.md#timeline-downloads)

In G2 the first Prelude graph kernels began about 7.88 ms before receipt on both ranks. The remaining wait moved to the Core fence. On rank 0, the interval between the last Prelude kernel and first Core kernel grew from 0.106 to 8.290 ms. Counting only Coda to Prelude would greatly overstate the gain.

### W3 · 4,096 input and 128 output tokens

![W3 complete request](charts/pr4/c1/W3-request.png)
![W3 first Decode](charts/pr4/c1/W3-handoff.png)

[Ops-only trace excerpt](data/pr4/c1/W3-ops-transition.json.gz) · [Full trace excerpt](data/pr4/c1/W3-full-transition.json.gz) · [Read the traces](data/pr4/c1/README.md#timeline-downloads)

Eight Prefill chunks preceded Decode. In G2, the first GPU work belonging to Prelude began about 0.31 ms before receipt on both ranks. Its **graph** started at +0.628 ms on rank 0 and −0.231 ms on rank 1. Earlier host submission does not guarantee both graphs start early. The full transition to Core 0 still shortened in this ops-only sample.

## GPU and host costs under instrumentation

Ops-only mapped every device kernel to a CPU launch in a worker pass on both ranks. The compute stream in each trace was 17. W1 had 5 Prefill passes and 635 Decode passes. W3 had 40 and 635. W3 uses segmented graphs, so CUDA launch counts can exceed pass counts. Neither workload changed the number of graph launches or kernels between F and G2.

| Per rank, F and G2 | Passes | Graph launches | GPU kernels | GPU copies |
|---|---:|---:|---:|---:|
| W1 Prefill | 5 | 5 | 1,065 | 15 |
| W3 Prefill | 40 | 376 | 9,392 | 148 |
| W1 or W3 Decode | 635 | 635 | 122,444 | 1,905 |

The largest Prefill kernel by cumulative duration was a Humming projection. In Decode the leading kernel was an NVJET kernel on rank 0 and the Inkling all-reduce/conv kernel on rank 1. Rank 1’s leading fused kernel took 108.39 → 124.74 ms in W1 and 111.65 → 127.29 ms in W3 across 6,096 launches per trace. It can include waiting for its peer. The traces do not isolate communication time. At the CPU level, most measured worker time was in Decode. For rank 0, the Decode worker ranges totaled 787.29 → 835.21 ms in W1 and 821.47 → 864.21 ms in W3, including CUDA API calls and waits.

| Ops-only, ms · F → G2 | Kernel union | Time with no recorded GPU activity | Host sync calls, union |
|---|---:|---:|---:|
| W1 Prefill · rank 0 | 11.73 → 11.93 | 3.13 → 2.62 | 4.03 → 4.83 |
| W1 Prefill · rank 1 | 12.50 → 11.83 | 2.64 → 2.67 | 0.04 → 0.04 |
| W1 Decode · rank 0 | 672.39 → 667.22 | 209.79 → 260.78 | 69.97 → 52.24 |
| W1 Decode · rank 1 | 805.30 → 851.69 | 76.92 → 76.31 | 1.35 → 1.40 |
| W3 Prefill · rank 0 | 182.55 → 183.95 | 19.78 → 24.27 | 27.22 → 24.78 |
| W3 Prefill · rank 1 | 195.91 → 200.92 | 6.44 → 6.43 | 0.26 → 0.26 |
| W3 Decode · rank 0 | 678.02 → 673.09 | 240.46 → 280.34 | 68.21 → 44.11 |
| W3 Decode · rank 1 | 835.09 → 869.85 | 83.41 → 83.59 | 1.38 → 1.43 |

Inter-rank skew did not generally improve. Median absolute first graph launch skew across Decode passes increased from 374 to 547 µs in W1 and 406 to 517 µs in W3. P95 increased from 1,211 to 1,503 µs and 1,331 to 1,492 µs. The gap measurement covers the time between the first and last matched GPU activity within a phase. It excludes the inter-phase gap. Sync calls are classified by start relative to the sampling receipt. GPU activity, API time and CPU wait can overlap.

[Phase measurements](data/pr4/c1/phase.csv) · [Absolute changes including API time and copy costs](data/pr4/c1/phase-change.csv) · [Kernels](data/pr4/c1/kernels.csv) · [Signed rank skew](data/pr4/c1/skew.csv)

### Why the timings stay separate

Each mode has one trace per shape per arm on each device. Diagnostics record CPU ranges, CUDA runtime calls, and kernels. Full mode adds shapes, memory events and Python stacks. Full mode substantially perturbs the boundary. In W1 the rank 0 Coda-to-Core interval **increased from 86.19 to 112.13 ms** with G2. The profiling modes agree on the order of scheduler events but give different timing estimates.

| Coda end to first Core kernel, ms | W1 F → G2 | W3 F → G2 |
|---|---:|---:|
| Ops-only, rank 0 | 12.35 → 8.87 | 4.53 → 1.55 |
| Ops-only, rank 1 | 12.49 → 8.78 | 5.03 → 1.47 |
| Full, rank 0 | 86.19 → 112.13 | 7.00 → 5.87 |
| Full, rank 1 | 86.31 → 112.84 | 8.98 → 6.13 |

Even the ops-only end-to-end samples took longer for G2, from 936.0 to 972.5 ms and 1,183.7 to 1,229.4 ms. Those instrumented runs cannot establish end-to-end acceleration. Their consistent finding is the ordering of submission and commit. The paired client data provide the separate evidence of a shorter first delivery gap.

[Mode checks and profiled durations](data/pr4/c1/profile-checks.csv) · [Full memory and stack summary](data/pr4/c1/full.csv) · [Top operators and Python frames](data/pr4/c1/full-detail.csv)

## Execution controls and scope

- Two H100 80 GB HBM3 devices on the same NV18 host. PyTorch 2.14.0+cu130, CUDA 13.0, CUPTI 13.0.85, Triton 3.8.0 and vLLM 0.35.0rc0 at `6b013f5`. The engines report `dtype=torch.bfloat16`, checkpoint quantization `inkling2` and `kv_cache_dtype=auto`. The supplement kept the model’s native quantized weights. It did not independently enumerate every parameter, cache dtype or accumulation flag.
- Both workers reported three passes with independent per-pass state, 3,072 KV blocks across 12 groups and 185 graphs. The server reported 13,919 effective KV tokens. Both diagnostic services reported 689,963,008 bytes per rank for graph startup. The largest recorded allocator event values matched across arms within each shape. These are observations from allocator events, with no inference about peak uninstrumented memory. [Resources](data/pr4/c1/resource-checks.csv)
- The two shapes are the n=8, C1 W1 and W3 subsets. This run adds no native, G1, G3, n=64, competing-request, fairness or model-quality comparison. For standalone results, see the [separate RTX 3080 comparison](PR4-LOCAL.md#independent-tp2-speed-check).
- [Original comparison protocol](https://github.com/InferMatrixLab/vllm-rlt/blob/7a4070d43eb2a33b59989cc3f2e19ed1438bb411/.agents/skills/vllm-rlt-review-pr/references/ab-evidence.md#single-request-profiling-analysis) · [Review data index](data/pr4/c1/README.md) · [First-Decode evidence](data/pr4/c1/handoff.csv)
