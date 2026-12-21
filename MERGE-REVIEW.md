# Faster Inkling inference on two GPUs · A guide to four PRs

[中文汇报](MERGE-REVIEW.zh-CN.md) · [Nine configurations](#nine-configurations-on-the-same-workloads) · [Submitted heads and diffs](reports/STATUS.md) · [#257 review threads](reports/257-REVIEW.md) · [W1–W7 measurements](reports/W1-W7.md) · [All studies](README.md)

With 32 long prompts in flight on two H100s, **native vLLM delivered 193 output tokens/s, the three TP changes delivered 431, and adding the scheduling change brought that to 510**. On the same requests, P95 time to first token fell from **19.45 seconds to 8.67, then to 6.76**.

I suggest reviewing [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) first, then [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) and [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) in parallel. Together they cleared all 70 median W1–W7 checks. I've kept [#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) in **Draft** for a separate decision. How much longer should a new short prompt wait so that long prompts already in the queue finish sooner?

## W1–W7 vs native vLLM

| Two H100 SXMs, TP2 | Native vLLM | Three TP changes (F) | F plus scheduling (G2) |
|---|---:|---:|---:|
| W1 · 128 in, 128 out, 64 requests one at a time · output tok/s | 172.17 | 179.54 | 179.62 |
| W1 · time to first token, P95 ms | 35.95 | 30.79 | 31.21 |
| W4 · 4,096 in, 128 out, 32 concurrent · output tok/s | 192.56 | 430.87 | 510.00 |
| W4 · time to first token, P95 seconds | 19.45 | 8.67 | 6.76 |
| W1–W7 cases meeting all five thresholds | Reference | 14/14 | 14/14 |

**F** combines #257, #292 and #293 with the original scheduler. **G2** adds first-decode lookahead and priority for admitted requests from #294. Both [measured builds](tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch) (`61466c5` and `48cb5a0`) used reply rotation, JIT warmup, five FULL prefill capacities and a 72-token PIECEWISE bucket. Compare the [measured launch settings](tools/pr4/README.md#runtime) with the [defaults](#what-changes-for-an-existing-server).

**Read across one row.** The left half shows F and the right half shows G2. Both use the same native vLLM reference. Higher is better and 100% means parity. Throughput scores use candidate / native. Latency scores use native / candidate. TTFT measures the wait for the first token. TPOT averages time per subsequent token within a request. C is concurrency and N is requests per window.

![W1–W7 throughput and latency for F and G2 relative to native vLLM. Both cleared 70 of 70 median checks across 14 cases.](reports/tp2-w1-w7-en.svg)

**Take W4 as an example.** G2 delivered **264.9% of native throughput**, or about **2.65×**. To isolate the contribution of #294, compare G2 with F on that same row. Throughput rose from 430.87 to 510.00 tok/s, a gain of **18.37%**. On W1 with 64 requests served one at a time, the gain was just **0.05%**. A scheduler has little to reorder with one active request.

[Enlarge heatmap](reports/tp2-w1-w7-en.svg) · [Absolute values and scores](reports/W1-W7.md) · [126 windows](reports/data/w-windows.csv) · [Individual scores below 95%](reports/W1-W7.md#thresholds-and-individual-rounds)

## What each PR changes

Both #292 and #293 branch from #257. You can review them independently and I'll rebase both once #257 lands. Draft #294 applies directly to `vllm-rlt-plugin2`. The first three rows below use the submitted revisions and separate controls, so the percentages cannot be added. [Builds and controls](reports/STATUS.md)

| Change | What users run into | What changed in the matched test |
|---|---|---|
| [#257 · Reuse a larger graph](profiles/PROFILE-257.md) | Three of eight requests finish, and the remaining five fall out of graph replay into eager mode. | On Variable C8, output jumped from 376 to 633 tok/s (**+68.4%**) using the same 160 graphs/rank. Single-request 128/128 already hit an exact width-1 graph (+1.6%). |
| [#292 · Reduce worker calls](profiles/PROFILE-292.md) | Even with 100% graph hits, each loop pass pays CPU dispatch and input-prep overhead. | At concurrency one with 128 input and 128 output tokens, throughput rose from 138 to 172 tok/s (**+24.6%**) over #257. All 640 scheduler passes stayed intact while worker RPCs dropped from 1,280 to 640. |
| [#293 · Launch fewer graphs during prefill](profiles/PROFILE-293.md) | For short prompts, launching dozens of PIECEWISE graph regions can take a large share of TTFT. | At 128 input tokens, median TTFT dropped from 30.06 ms on #257 to 29.58 ms with warmup alone, then **23.43 ms** with FULL capacities as prefill graph launches fell from 53 to 5 per rank. |
| [#294 · Start decode sooner and change queue order](PR4-PROFILING.md) | The first token arrives quickly but the second can stall. Long prompts compete with new arrivals for prefill time. | In a separate serial F → G2 check (128/128, no competing requests), the median gap between tokens 1 and 2 dropped from 8.66 to **5.15 ms**, with no other requests to reorder. |

## Nine configurations on the same workloads

**Study 01 used earlier builds of #292, #293 and #294.** A gives native measurements and B is unmodified Plugin2. Compare B → C for #257, C → D for #292 and C → E for #293. F combines the three TP changes. The last three columns add #294 to F. G1 enables lookahead, G2 adds priority for admitted requests and G3 also lets waiting prompts share the prefill budget.

![Nine earlier configurations. Fixed C8 throughput rose from 92.8% to 138.5% of native, while variable C8 still had longer P95 gaps between tokens.](reports/tp2-overview-en.svg)

- **Fixed C8 shows where padding helps.** Throughput went from 92.8% of native on B to 135.4% on C and 138.5% on F. Most of the gain was already present with #257 alone.
- **Serial 128/128 separates dispatch from prefill.** Adding #292 raised the throughput score from 80.9% on C to 105.0% on D. Adding #293 to C raised the median TTFT score from 81.0% to 104.2% on E. F beat native on both measures.
- **Variable C8 exposes a streaming cost.** F delivered 128.1% of native throughput, yet its P95 inter-token latency (ITL) was 23.80 ms vs 19.60 ms on native. The score of 82.3% reflects those longer pauses. ITL is reported separately from the five threshold checks.

In [this study](README.md#native-comparison), each cell uses the median of three windows per service. G1 ran four of the eight workloads. Green marks parity or better, amber marks 95% to below 100% and red marks scores below 95%. A dash means no paired measurement in this study. The 65- and 72-token boundary probes are reported separately. **Use the table above for individual PRs and [W1–W7](#w1w7-vs-native-vllm) for the combined submitted versions.**

[Enlarge heatmap](reports/tp2-overview-en.svg) · [Chart data](data/tp2/vs-native.csv) · [Historical revisions](data/tp2/revisions.json) · [G1 follow-up](README.md#lookahead-retest)

## The main questions on #257

**Five live requests can use an eight-row graph. The three padded rows must never claim request KV pages, change short-convolution history or take part in sampling.** Inkling executes a Prelude, one or more Core passes, and a Coda, and the scheduler can still change the batch between any two passes. FULL captures an entire pass. PIECEWISE keeps parts of the pass outside the graph.

- **Who picks the width?** Per `@bjf-frz`'s [follow-up note](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4907810851), I dropped `full_depth_decode` from the scheduler so the worker classifies only the current operation from `step.spans` (a direct Core group still agrees on pass index and `last_core`). One-token-per-request decode uses a FULL graph sized by rows. Prefill chunks (even a final 1-token chunk) and mixed batches use PIECEWISE graphs sized by total live tokens. The graph manager picks the smallest compatible shared bucket.
- **What if one GPU is missing a graph?** At startup, `parallel_graph.py` exchanges actual capture inventories once across the TP CPU group and retains only sizes whose mode, operations, passes, and layouts match on every rank, adding zero per-step collectives. If no shared bucket fits before dispatch, all ranks run eagerly together. Once a graph is selected, if one rank fails local row or metadata binding, the worker exits so the executor can stop the group. A rank that switched to eager on its own could strand peers in a collective. This applies identically to padded (5 → 8) and exact (8 → 8) hits.
- **Which limits are real vs hardcoded?** Graph eligibility no longer requires a particular layer count, hidden size, loop count, `variable_depth` value or TP degree. The real runtime requirements are independent per-pass KV, masked-slot support in attention and short convolution, and a monitored MP executor. We've tested TP2 and TP4. TP8, multi-node, and real NCCL fault recovery remain unverified.
- **Where does DP2 stand?** In review, `@bjf-frz` hit an assertion where native DP synchronized width 3 before RLT widened it to 4. [I asked for the reproducing branch](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4910249045), and added a guard (plus a CPU test) that preserves DP-synchronized widths. Since `LoopWorker` still gates on `DP=1` and `PP=1`, an end-to-end DP2 run is still open. I can check it once a reproducing branch is available.

[All ten inline comments mapped to source and tests](reports/257-REVIEW.md) · [H100 state checks](data/padding/correctness.json) · [RTX 3080 Fixed and VarLoop](data/rtx3080/correctness.json)

## What changes for an existing server?

| PR | With existing launch arguments | When to change the settings |
|---|---|---|
| #257 | The plugin CLI still defaults to eager. Eligible graph-enabled TP servers pad automatically with no new flag. | Check `RLT shared TP graphs` in the startup log to confirm shared buckets. |
| #292 | When no backend is specified and vLLM resolves local `mp`, eligible async Inkling TP servers combine RPCs and reuse compatible FULL decode Core inputs automatically. | Pass `--distributed-executor-backend mp` to keep native dispatch. Try striped reply rotation only if profiling shows reply handling stalling the output rank. |
| #293 | Warmup follows vLLM's existing `enable_jit_warmup` setting. No extra FULL prefill graphs are captured unless you supply capacities. | Supply `rlt_prefill_capacities` for short-prompt TTFT workloads. Stick with PIECEWISE if memory or streaming smoothness comes first. |
| #294 | Eligible async FCFS Inkling servers currently default to G2 (`running_first`). Sync, priority scheduling, other models, and unsupported setups stay untouched. | Try G1 (`lookahead`) for interactive chat. Use `legacy` or its alias `"default"` for the original scheduler. Omitting the key selects G2 on eligible servers. |

<details>
<summary>What prevents stale inputs, early sampling or an unsafe graph choice?</summary>

- [#292](https://github.com/NEMOyota/vllm-rlt/blob/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d/docs/serving.md#async-tp-execution) hooks backend selection only in the RLT CLI and leaves explicit backends, direct Python engines, and plain `vllm serve` alone. Any change in request order, slot, position, block ownership, or graph width invalidates the cached Core frame. Each pass keeps its own KV, and rotation only delegates homogeneous non-sampling decode receipts.
- [#293](https://github.com/NEMOyota/vllm-rlt/blob/a3aff04c0f014d27bcb3509d56668ef00cba6bfe/docs/cuda-graphs.md#optional-capacity-based-prefill) captures one pass at a time. Under our tested sizes, a fresh 123-token prompt uses FULL 128 while a 65-token prompt takes PIECEWISE 72 so it doesn't waste compute padding to 128 rows. Later chunks and mixed batches stay on normal dispatch (only chunk 1 of a 4,096-token prompt can use FULL).
- [#294](PR4-LOCAL.md#what-the-settings-mean) queues only the first decode Prelude while the final prefill sampling receipt is in flight. Core 0 still waits for the sampled token to commit. Optimized policies require independent per-pass KV and exclude prefix caching, KV transfer, speculation, early exit, and LoRA.

</details>

**Why keep rotation and FULL prefill optional?** On Variable C8, the #292 automatic path raised ITL P95 from 18.96 to 24.17 ms. Rotation brought it back to 18.12 ms, though C128 throughput varied across studies. On #293, adding FULL capacities over warmup alone raised Variable C8 ITL P95 from 17.85 to 25.71 ms and used another 62 MiB per GPU. Both #293 configurations registered 73 JIT keys per rank. None of the three services logged a compile warning in a measured window, so we cannot infer a cold-start gain.

<details>
<summary>Launch options used for the combined measurement</summary>

These options supplement a graph-enabled launch. Each `rlt_prefill_capacities` entry specifies `[token_limit, request_slots]`. We added `72` separately to the PIECEWISE capture list for this workload. Both lists are configurable.

~~~bash
--distributed-executor-backend vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor
--kernel-config '{"enable_jit_warmup":true}'
--additional-config '{"rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}'
~~~

On #294, merge `"rlt_inkling_scheduling":"lookahead"` (G1), `"running_first"` (G2), or `"shared_prefill"` (G3) into the same `--additional-config` JSON object. Requesting an optimized policy explicitly on an unsupported path raises a startup configuration error.

[Individual service arguments](profiles/repro/launches.json) · [Combined study commands](tools/pr4/README.md) · [Eligibility and compatibility](PR4-LOCAL.md)

</details>

## Should `running_first` be the default in #294?

G2 (`running_first`) beat F on median throughput in all 14 fixed-depth cases and won 38 of 42 same-round comparisons. **The median gain across cases was 1.31%. On W4 it was 18.37%.** TTFT P95 rose in four cases and ITL P95 rose in eight. Orange cells flag higher TTFT or TPOT P95. [ITL is reported separately](reports/data/three-builds.csv).

![What #294 adds across the 14 fixed-depth cases](reports/scheduling-en.png)

**Long prompts finished sooner, but new short prompts could wait longer.** Across 12 queue scenarios, G2 improved long-request completion P95 in all 12 and increased short-request TTFT P95 in 10 compared with F.

- **At 3,072 KV blocks**, TTFT P95 improved on three of four ShareGPT cases. Short TTFT P95 rose by about 9–13 ms on Mixed C8, `one-long` and `refill-short`. Staggered arrivals were more sensitive. Short TTFT P95 rose from 153 to 414 ms and fell to 270 ms with G3.
- **With 11 long prompts followed by five short ones**, G2 increased short TTFT P95 by 6.3% at 3,072 blocks while reducing end-to-end P95 for both groups. Halving the KV pool widened the gap to 5.2×. G2 stayed near 2.2 s while F fell from 2.07 to 0.43 s. In the reverse run, we reversed the service launch order and kept the request order fixed.

| Backlog · short TTFT P95 | F · Original | G1 · Lookahead | G2 · Running-first | G3 · Shared prefill |
|---|---:|---:|---:|---:|
| 3,072 blocks, main | 2,066 ms | 1,814 ms | 2,196 ms | 2,432 ms |
| 1,536 blocks, main | 434 ms | 431 ms | 2,251 ms | 2,266 ms |
| 1,536 blocks, reverse | 350 ms | 430 ms | 2,319 ms | 2,341 ms |

**Why did short prompts wait?** A [separate scheduler trace](data/pr4/opportunities.csv) counted requests that saw a later arrival admitted ahead of them. In the same tight backlog the counts were **9/16 on F and 0/16 on G2**. Across the full set of observed queues they were 18/132 and 0/132. G2 kept arrival order more strictly. A short prompt at the back could therefore wait for substantial work ahead of it.

Only admitted requests qualify for aging promotion on G2. The 16-dispatch threshold gives new arrivals no guaranteed wait cap. Changing the aging rules alone reproduced G2's schedule in 18/18 CPU replays. Changing only the sort left the short probe's admission time unchanged. G3 can share up to half the prefill budget with one or two waiting prompts if they fit in full without adding another chunk to the running prompt. That condition never held in the tight backlog.

**I'd start with G2 for sustained long-prompt throughput and G1 for interactive chat mixed with long documents.** G3 improved short TTFT P95 over G2 in five of 12 cases, so I'd keep it optional. Finite arrival tests cannot prove a maximum wait time. If maintainers prefer to protect interactive traffic by default, I'm open to switching #294 to G1 before marking it ready.

[Queue measurements](QUALIFICATION.md#fairness-when-a-long-queue-forms) · [Medians by scenario](data/pr4/medians.csv) · [Replay controls](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue)

## What the tests establish

<details>
<summary>All 70 scores with native and F measurements side by side</summary>

![All 70 median checks for the three TP changes against native vLLM](reports/native-three-en.png)

</details>

- **Thresholds.** Inkling-2 Mini VarLoop, BF16 compute, three Core passes and 3,072 KV blocks. Each service completed all 3,144 requests across 42 unprofiled windows. [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236) lists five measures per case, covering throughput and both P50 and P95 for TTFT and TPOT. F and G2 each cleared 95% on 70/70 three-round medians. [Five individual TPOT P95 scores](reports/W1-W7.md#thresholds-and-individual-rounds) fell short.
- **Comparability.** We started each service once. W6 and W7 used a newly frozen public ShareGPT sample. The historical prompts were unavailable. Native preemption counters rose by 18 over W3 C16 and W4, including warmups. On W4, 141/192 F streams had client-side interval-count mismatches. Those intervals measure when the client received events.
- **State checks.** At matched physical layouts, #257 reproduced all 2,136 token IDs and selected logprobs across 89 targets and kept all 288 guarded pages intact. #294 released resources for all 528 audited requests.
- **Scope.** [The four-GPU study covered #257 alone](README.md#four-gpu-check). With 55 graphs per GPU it retained 90.7–97.4% of the dense 655-graph throughput and saved 880 MiB per GPU at readiness. It reached 73.6–80.9% of native TP4 throughput. The earlier [65- and 72-token probes](LIMITATIONS.md) also trailed native on TTFT.
- **CI is still open.** [Documentation passed and CPU CI failed for all four PRs](reports/STATUS.md). The remote jobs stopped at a missing `torchvision` import. A separate local CPU run also exposed a CUDA call in an existing test. I'll rerun CI on the four branches after the upstream fix.

### How repeatable were the outputs?

**Across rounds within the same service**, the text or output token count differed in **46.15%** of native pairs (1,451/3,144), **47.84%** on F (1,504/3,144) and **34.89%** on G2 (1,097/3,144). All 432 serial pairs matched within each service. This measures repeatability. We did not grade answer quality.

**Across services in the same round**, F and G2 differed in 1,559/3,144 pairs, including 1,404 on ShareGPT. The two pairing methods answer different questions. Subtracting the rates cannot isolate a scheduler effect. At **20 of 433 positions** where both builds repeated their own answer three times, they consistently disagreed. The cause remains open. [Chart and pairing method](QUALIFICATION.md#output-behavior-and-evidence-limits) · [20 positions for replay](data/pr4/repeat-differences.csv)

[Windows and scores](reports/W1-W7.md) · [Paired CPU/GPU timelines](profiles/README.md) · [Offline verification](reports/verify.py) · [Download the interactive dashboard](charts/pr4/study-03.html)
