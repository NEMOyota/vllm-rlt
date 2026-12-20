# #294 on Plugin2 and the combined TP stack

[English briefing](MERGE-REVIEW.md) · [中文汇报](MERGE-REVIEW.zh-CN.md) · [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) · [Review heads](reports/STATUS.md)

[Performance wiki](README.md) · [H100 TP2](QUALIFICATION.md) · [Reproduction](tools/pr4/README.md) · [Local tables](data/pr4/local)

The [standalone candidate](https://github.com/NEMOyota/vllm-rlt/commit/e309a490f697d219b2816109aed00c31d75864a1) adds one commit to [Plugin2 7a4070d](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411). Its implementation and tests build without #257, #292 or #293. The H100 comparisons start from a different baseline, the combined TP stack. This page separates those questions.

## What the settings mean

| Mode | Behavior |
|---|---|
| `legacy` | Keep the original order and receipt handling. Older scripts that pass the string `default` explicitly also select this behavior. |
| `lookahead` · G1 | Allow the first Decode Prelude to enter the async queue while the last Prefill sample is outstanding. First Decode Core still needs the real token. |
| `running_first` · G2 | Add priority for admitted work, including the next chunk of a running prompt. Only admitted work can age into priority. |
| `shared_prefill` · G3 | Let a contiguous prefix of at most two whole prompts share up to half a contended Prefill budget. Check allocator room and estimated chunk count. Roll back a failed reservation before trying the unshared pack. |

Omitting the key selects G2 on eligible launches in this candidate. It preserves the original path for synchronous or priority scheduling, other models and incompatible features. An explicit optimized setting on an unsupported path raises a configuration error. See the [serving guide](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/docs/serving.md#inkling-scheduling) and [eligibility checks](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/vllm_rlt/core/scheduler.py#L355-L387).

## CPU regression and scheduling controls

| Build | Passed | Skipped | Failed on CPU | Same failing test on a CUDA worker |
|---|---:|---:|---:|---|
| Upstream Plugin2 | 666 | 201 | 1 | Passed |
| Standalone #294 | 746 | 201 | 1 | Passed |
| F + #294 | 1,011 | 201 | 1 | Passed |

All three CPU runs failed the same pre-existing [Looped Qwen test](https://github.com/InferMatrixLab/vllm-rlt/blob/7a4070d43eb2a33b59989cc3f2e19ed1438bb411/tests/plugin/test_looped_qwen35.py). It calls `torch.cuda.is_current_stream_capturing()` without a usable CUDA device. A separate CUDA run passed on each revision. The CPU-only suite remains red. The 80 targeted policy cases passed. Ruff, formatting, Mypy and the Git whitespace check passed on the frozen standalone head.

[CPU result table](data/pr4/local/cpu.csv) · [Targeted tests](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/tests/plugin/test_first_decode_lookahead.py) · [Sharing tests](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/tests/plugin/test_prefill_sharing.py)

**Deterministic replay.** Real schedulers and allocators consumed fixed request arrivals and synthetic receipts. All 153 cases produced the same trace on repetition. All 27 upstream controls matched legacy, Sync and Priority on the candidate. All 63 standalone #294 traces matched the combined tree. All nine default G2 traces matched explicit G2. In the small CPU pressure case, legacy issued 129 Core dispatches with four preemptions. G2 issued 123 with three. This measures scheduling decisions only.

[Traces and counters](data/pr4/local/cpu-replay.csv) · [Pair checks](data/pr4/local/cpu-summary.json) · [Replay code](tools/pr4/tools/replay.py)

### Can older work still progress under continuous arrivals?

A second deterministic CPU test submitted 24, 72 or 144 additional arrivals after a designated probe. It used 8 sequence slots, a 16-token budget and 48 or 256 synthetic KV blocks. All 72 schedules drained all 6,288 requests and returned the allocator to its initial state. Repeating all 72 produced identical results. No later arrival received its first admission ahead of the probe. Lengthening the incoming stream left the probe’s first admission unchanged in these cases.

The table shows **ticks to admission / first output / completion** at 48 blocks with 144 later arrivals. A tick is one scheduler iteration in the test harness. There is no GPU clock in this test.

| Probe | Legacy | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| Short behind one long | 11 / 16 / 66 | 11 / 16 / 61 | 11 / 16 / 51 | 1 / 6 / 41 |
| Long behind seven short | 6 / 36 / 89 | 6 / 41 / 88 | 6 / 41 / 88 | 6 / 41 / 88 |
| Short behind eleven long | 135 / 142 / 213 | 135 / 141 / 194 | 184 / 189 / 224 | 174 / 179 / 214 |

The backlog probe waited 49 more ticks for G2 admission than for legacy. G3 recovered ten of those ticks. The probe had 18 snapshot-eligible Prelude opportunities before admission under G2 and three under legacy. A snapshot checks resources at scheduler entry. Another reservation in that dispatch can consume the same capacity. These counts cannot prove that an alternate pack would have worked. This finite test establishes neither a maximum wait nor progress under unbounded overload.

[All 72 schedules](data/pr4/local/sustained.csv) · [Progress test](tools/pr4/tools/progress_cpu.py)

### Which part of running-first changes the queue?

We separated two behaviors of [ReadyQueueView](https://github.com/NEMOyota/vllm-rlt/blob/e309a490f697d219b2816109aed00c31d75864a1/vllm_rlt/core/ready_queue.py#L218-L279). One sorts admitted requests first. The other changes which ready requests can gain priority after waiting. Under G2, waiting arrivals no longer compete for aging priority and the all-entry case bypasses this promotion. This is distinct from changing the existing 16-dispatch threshold.

The [CPU diagnostic](tools/pr4/tools/order_probe.py) replaces the sort operation inside the ready-queue module for the duration of one test. The official policies stay unchanged. We ran 18 combinations of arrival stream, stream length and KV budget with the four combinations below. The unmodified behavior in both controls matched the earlier trace and counters in all 36 comparisons.

| In-process control | Running-first sort | G2 aging rules | Backlog probe admission / first / completion | Total preemptions over 18 cases |
|---|---|---|---:|---:|
| G1 | Off | Off | 135 / 141 / 194 | 81 |
| Sort only | On | Off | 135 / 141 / 194 | 55 |
| Aging rules only | Off | On | 184 / 189 / 224 | 0 |
| G2 | On | On | 184 / 189 / 224 | 0 |

**Disabling waiting-request promotion was sufficient to reproduce the G2 trace in all 18 CPU cases.** The backlog timing shown uses 48 blocks and 144 later arrivals. Changing just the sort left the probe's three milestones unchanged in all 18 cases, although it changed the full schedule in six. Both behaviors can affect the scheduler. Here the aging rules explain the delayed probe. For every G2 ready view, the admitted requests already sorted ahead of the remaining work. These controls isolate the effect on a synthetic CPU trace. They cannot attribute a number of milliseconds on the H100s to one branch.

[All policy combinations](data/pr4/local/order-ablation.csv)

The two sweeps of 72 tests produced byte-identical CSVs. The new switches are local controls and are unavailable to the serving process.

## RTX 3080 correctness

The main run used four 20 GB RTX 3080s. Twenty correctness services checked 1,334 requests. Four independent TP2 performance services measured 60 windows. A later TP1 check used two extra unmodified upstream services. All checks below used the same frozen vLLM revision as the H100 campaign.

| Comparison | Evidence |
|---|---|
| TP2 upstream vs standalone G2 | 72/72 request outputs matched, covering 554 generated tokens. Explicit legacy also matched. |
| TP2 combined F vs G1, G2, G3 | 84/84 matched for each comparison, covering 612 tokens per arm. Includes mixed loop depths and a 513-token prompt across chunks. |
| Sync vs Async, Graph | 54/54 matched on TP1, 72/72 on TP2 and 72/72 on TP4. |
| Eager vs Graph | 72/72 matched for each TP2 and TP4 comparison in both scheduling modes. TP1 matched 45/54 in both modes. The same nine differences appeared upstream. Within either execution mode the candidate matched the upstream TP1 control 54/54. |
| Tight KV, standalone TP2 | 100 blocks, 26 requests, four actual preemptions. All requests completed and released their resources. The workload included greedy and temperature 0.85 sampling. |
| Cancellation after submission, combined TP2 | Eight checks passed, covering in-flight ownership, late sampling receipt, zero accounting, suppressed delivery and page/slot reuse. |

A supplemental SM86 diagnostic stopped before submitting requests. The development HTTP endpoint [serializes scalar ranks as strings](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/entrypoints/serve/dev/rpc/api_router.py#L53-L59). The client expected integers. We corrected only the diagnostic assertion and tested the route with mock ranks. We kept the failed attempt and released the SM86 services. The H100 observer results are reported independently.

[Service inventory](data/pr4/local/sm86-cases.csv) · [Token checks](data/pr4/local/sm86-outputs.csv) · [Cancellation checks](data/pr4/local/cancel.json) · [Coverage and local archive hash](data/pr4/local/coverage.json)

## Independent TP2 speed check

The comparison was unmodified Plugin2 against that same tree plus #294 with the key omitted. Each service used async scheduling, a 256-token chunk budget, eight slots and 1,024 blocks. The two builds ran simultaneously on separate GPU pairs, then swapped pairs with fresh services. Deltas below compare the medians of three measured windows per service. Latency increases are unfavorable.

| Test | Output tok/s Δ, pair assignment 1 / 2 | TTFT P95 Δ | TPOT P95 Δ |
|---|---:|---:|---:|
| Single request, 128/16 | +0.8% / +1.5% | +3.1% / +0.2% | −2.4% / −1.7% |
| Fixed C8, 128/20 | −0.9% / −7.0% | −7.5% / −12.9% | −11.9% / −13.6% |
| Mixed C8 | −2.1% / −2.6% | +27.1% / −4.8% | −2.3% / −0.8% |

Standalone #294 reduced fixed C8 TPOT P95 in both assignments while losing throughput. Mixed C8 TTFT P95 changed direction after swapping devices. Additional single-request checks at 65 and 72 input tokens changed throughput by −0.01% to +1.72%. These short diagnostics use different lengths and hardware from W1–W7.

[All 60 windows](data/pr4/local/sm86-speed.csv) · [Median changes](data/pr4/local/sm86-speed-contrast.csv)
