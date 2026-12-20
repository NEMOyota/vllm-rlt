# Faster Inkling inference on two GPUs · A guide to four PRs

[中文汇报](MERGE-REVIEW.zh-CN.md) · [Submitted heads and diffs](reports/STATUS.md) · [#257 review threads](reports/257-REVIEW.md) · [W1–W7 measurements](reports/W1-W7.md) · [All studies](README.md)

**With 32 long prompts in flight, two H100s delivered 193 output tokens/s on native vLLM, 431 with the three TP changes, and 510 after adding #294.** Users near the slow end of this workload also saw their first token sooner. The 95th percentile fell from **19.45 seconds to 8.67, then 6.76**.

The three TP changes already passed all 70 median performance checks. Reviewers can decide on them while discussing a separate question in #294. How much longer should a new short prompt wait so that an admitted long prompt can finish sooner?

| Two H100 SXMs, TP2 | Native vLLM | Three TP changes (F) | F plus scheduling (G2) |
|---|---:|---:|---:|
| W1 · 128 in, 128 out, 64 requests one at a time · output tok/s | 172.17 | 179.54 | 179.62 |
| W1 · time to first token, P95 ms | 35.95 | 30.79 | 31.21 |
| W4 · 4,096 in, 128 out, 32 concurrent · output tok/s | 192.56 | 430.87 | 510.00 |
| W4 · time to first token, P95 seconds | 19.45 | 8.67 | 6.76 |
| W1–W7 cases meeting all five thresholds | Reference | 14/14 | 14/14 |

**F** combines #257, #292 and #293 with the original scheduler. We explicitly enabled reply rotation and JIT warmup, configured five FULL prefill capacities and included 72 in the PIECEWISE sizes. **G2** adds #294 with first-decode lookahead and priority for admitted requests. These numbers describe those settings. [What happens on an existing server](#what-changes-for-an-existing-server) depends on how it starts.

## What each PR buys

Start with [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257). Both [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) and [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) branch from it and can be reviewed in either order. [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) applies directly to Plugin2. The first three comparisons below come from a separate matched study. Each has its own control. Adding the percentages would overstate the gain.

| Change | What users run into | What changed in the matched test |
|---|---|---|
| [#257 · Reuse a larger graph](profiles/PROFILE-257.md) | Three of eight requests finish. The remaining five can lose graph replay. | At up to eight variable-length requests in flight, output rose from 376 to 633 tok/s (**+68.4%**) at 160 graphs per rank. A single 128/128 request already fit a graph and gained 1.6%. |
| [#292 · Reduce worker calls](profiles/PROFILE-292.md) | Each loop pass costs CPU time even when the GPU work is small. | On a single 128/128 request, throughput rose from 138 to 172 tok/s (**+24.6%**) over #257. The scheduler still issued 640 passes. Remote calls fell from 1,280 to 640. |
| [#293 · Launch fewer graphs during prefill](profiles/PROFILE-293.md) | For short prompts, launching each piece of a graph takes a substantial share of the wait. | At 128 input tokens, median time to first token fell from 30.06 ms on #257 to 29.58 ms with warmup alone, then **23.43 ms** with FULL capacities. Prefill graph launches per rank fell from 53 to 5. |
| [#294 · Start decode sooner and change queue order](PR4-PROFILING.md) | The first token can arrive well before the second. Under load, long prompts also compete for their next chunk. | In a separate F → G2 test with one 128/128 request at a time, the median gap between tokens one and two fell from 8.66 to **5.15 ms**. With no competing requests, this isolates the handoff. |

## The main questions on #257

**Five requests can borrow an eight-row graph. The extra three rows must never own KV pages, update short-convolution history or produce tokens.** The scheduler can still change the group at every pass. Inkling normally runs a Prelude, one or more Core passes, then a Coda. FULL captures a whole pass. PIECEWISE lets parts of that pass run outside the graph.

**Who picks the width?** In the [follow-up review](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4907810851), bjf-frz withdrew the earlier suggestion to pass `full_depth_decode` from the scheduler. The worker considers only this operation. A direct Core group must still agree on the pass index and whether this is the last Core pass. One decode token per request can use a FULL graph sized by rows. Prompt chunks and mixed work use PIECEWISE graphs sized by total tokens. The final single token of a prompt is still prefill. The graph manager picks the smallest compatible size.

**Can one GPU take a different path?** The parallel layer compares actual captures at startup. Workers retain only sizes whose mode, operations, passes and layouts agree. This adds no per-step collective. Before selection, if nothing fits, all ranks can run eagerly. After selection, if one rank cannot bind its local rows, it exits so the executor can stop the group. A peer may already be waiting in a collective. This rule covers both 5 → 8 padding and an exact 8 → 8 hit.

**Which limits are essential?** Each pass needs its own KV. Attention and short convolution must handle masked rows. The executor must notice when any worker exits. The code no longer pins the layer count, hidden size, loop count, VarLoop checkpoint or a particular TP degree. The evidence covers TP2 and TP4. TP8, multiple hosts and recovery from a real NCCL failure remain unverified.

**What about DP2?** The reviewer saw vLLM synchronize a width of three and RLT expand it to four. [NEMOyota asked for the reproducing branch](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4910249045). The guard preserves the synchronized descriptor in a CPU test. The worker still requires DP=1 and PP=1. The original DP2 scenario remains open.

[All ten inline comments mapped to source and tests](reports/257-REVIEW.md) · [H100 state checks](data/padding/correctness.json) · [RTX 3080 Fixed and VarLoop](data/rtx3080/correctness.json)

## What changes for an existing server?

| PR | With the existing launch arguments | When to change the settings |
|---|---|---|
| #257 | The plugin CLI still defaults to eager. Eligible graph-enabled servers pad automatically using the existing configuration. | Check `RLT shared TP graphs` at startup. There is no extra padding flag. |
| #292 | When no backend was specified and vLLM picked local multiprocessing, eligible async Inkling TP servers combine calls. Compatible FULL decode graphs can reuse prepared Core inputs. | Explicit `--distributed-executor-backend mp` keeps native dispatch. Try striped replies if handling acknowledgements delays the output rank. |
| #293 | Warmup follows vLLM’s JIT setting. No additional FULL prefill graphs are captured unless capacities are supplied. | For short fresh prompts, supply capacities and let the worker choose the route. If memory or consistent streaming matters more, start with PIECEWISE alone. |
| #294 | Eligible async first-come, first-served Inkling servers select G2. Sync, priority scheduling, other models and unsupported combinations keep their original path. | Compare G1 for interactive traffic. Use `legacy` to restore the original policy. Passing the literal value `"default"` is a legacy alias. Omitting the key selects G2 on eligible servers. |

<details>
<summary>What prevents stale inputs, early sampling or an unsafe graph choice?</summary>

- [#292](https://github.com/NEMOyota/vllm-rlt/blob/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d/docs/serving.md#async-tp-execution) selects its executor through the RLT CLI. It leaves explicit backends, direct Python engines and plain vLLM alone. A change in request order, slot, position, block ownership or graph width forces fresh preparation. Each pass still has its own KV. Rotation delegates only uniform decode acknowledgements that contain no sampled tokens.
- [#293](https://github.com/NEMOyota/vllm-rlt/blob/a3aff04c0f014d27bcb3509d56668ef00cba6bfe/docs/cuda-graphs.md#optional-capacity-based-prefill) records one pass at a time. In the measured setup a fresh 123-token prompt can use FULL 128. A 65-token prompt takes PIECEWISE 72 to avoid computing 128 rows. Later chunks and mixed batches keep normal dispatch. Only the first chunk of the 4,096-token test could use FULL.
- [#294](PR4-LOCAL.md#what-the-settings-mean) lets the worker queue the first decode Prelude while the sampling reply is in flight. The first Core must still wait for the sampled token to be committed. The optimized policy requires independent per-pass KV and excludes prefix caching, KV transfer, speculation, early exit and LoRA.

</details>

**Why keep the options?** At variable concurrency eight, #292’s automatic executor increased the P95 gap between streamed tokens from 18.96 to 24.17 ms. Rotation measured 18.12 ms. For #293, adding FULL capacities to warmup increased the same metric from 17.85 to 25.71 ms and used 62 MiB more per GPU. Both #293 arms registered 73 JIT keys per rank. None of the three controls logged compilation warnings during timed windows, so the test cannot establish a cold-start improvement.

<details>
<summary>Launch options used for the combined measurement</summary>

These are individual arguments for a graph-enabled launch. Each capacity specifies a token limit and a request slot count. We included 72 separately in the PIECEWISE capture list to suit this workload. Operators can supply different sizes.

~~~bash
--distributed-executor-backend vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor
--kernel-config '{"enable_jit_warmup":true}'
--additional-config '{"rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}'
~~~

On #294, add `"rlt_inkling_scheduling":"lookahead"` to the same `--additional-config` JSON object to select G1. Use `running_first` for G2 or `shared_prefill` for G3. An explicit optimized policy on an unsupported path raises a configuration error.

[Individual service arguments](profiles/repro/launches.json) · [Combined study commands](tools/pr4/README.md) · [Eligibility and compatibility](PR4-LOCAL.md)

</details>

## Should running-first be the default?

G2 improved median throughput in 14/14 cases and won 38/42 same-round comparisons against F. **The median gain across cases was 1.31%. W4 gained 18.37%.** Time to first token (TTFT) P95 rose in four cases. The P95 interval between streamed tokens (ITL) rose in eight. Orange cells below show slower P95s for TTFT or time per output token (TPOT).

![What #294 adds across the 14 fixed-depth cases](reports/scheduling-en.png)

**Long requests finished sooner. New short prompts usually waited longer.** Compared with F, G2 reduced P95 completion time for long requests in all 12 queue scenarios. Short-request TTFT P95 increased in ten. Here is what happened when eleven long prompts queued ahead of five short ones with half the KV budget, 1,536 blocks.

| Short TTFT P95 | F · Original | G1 · Lookahead | G2 · Also prioritize admitted work | G3 · Also share prefill |
|---|---:|---:|---:|---:|
| Main order | 434 ms | 431 ms | 2,251 ms | 2,266 ms |
| Reverse order | 350 ms | 430 ms | 2,319 ms | 2,341 ms |

G2 lets only admitted work gain priority as it waits. The 16-dispatch promotion threshold gives new arrivals no guaranteed wait limit. Applying that aging rule alone reproduced the G2 schedule in all 18 CPU replays. Changing the sort alone left the short probe’s admission time unchanged. G3 can share up to half the competing prefill budget with at most two whole prompts from the queue head if the long request should need no extra chunk. That condition never triggered in the tight backlog.

**Recommendation.** Use G2 for sustained long prompts. Compare G1 first for a chat service mixing short questions and long documents. G3 recovered some of the short-prompt wait under staggered arrivals at normal capacity (414 → 270 ms) and helped in 5/12 scenarios over G2. Keep it optional. Finite arrival tests establish no hard waiting bound. [Queue measurements](QUALIFICATION.md#fairness-when-a-long-queue-forms) · [Replay controls](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue)

## How much confidence should we place in the numbers?

![All 70 median checks for the three TP changes against native vLLM](reports/native-three-en.png)

- **Test design.** Inkling-2 Mini VarLoop, BF16 compute, three Core passes and 3,072 KV blocks. Each configuration completed 3,144 requests in 42 measured windows. Under [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236), we compared output rate and P50/P95 of TTFT and TPOT. Rates use candidate / native. Latencies use native / candidate. Both builds met the 95% threshold on 70/70 medians across three rounds. [Five individual TPOT P95 rounds](reports/W1-W7.md#thresholds-and-individual-rounds) fell short.
- **Comparability.** One server start per configuration. W6 and W7 used a newly frozen public ShareGPT sample. Native preemption counters rose by 18 across the W3 C16 and W4 intervals, including warmup. On W4, 141/192 F streams had an interval-count mismatch. The intervals measure what the client saw.
- **Correctness.** With physical layouts matched, #257 reproduced all 2,136 token IDs and selected logprobs across 89 targets. All 288 guarded pages stayed intact. The #294 observer saw all 528 requests release their resources. In free generation, 1,559/3,144 F/G2 outputs differed. Native vLLM differed across rounds on 1,451/3,144 pairs. Those comparisons ask different questions. At 20 positions each build consistently reproduced its own distinct result. [The cause remains open](QUALIFICATION.md#output-behavior-and-evidence-limits).
- **Scope.** [#257 on four GPUs](README.md#four-gpu-check) delivered 90.7–97.4% of dense throughput with 55 graphs versus 655, saving 880 MiB per GPU at readiness. This was 73.6–80.9% of native TP4 throughput. The earlier [65- and 72-token probes](LIMITATIONS.md) also missed the first-token target.
- **Merge checks.** [All four documentation jobs passed. CPU CI is still red](reports/STATUS.md). The jobs stopped on a missing `torchvision` import. Rerun CI after the upstream fix.

[Windows and scores](reports/W1-W7.md) · [Paired CPU/GPU timelines](profiles/README.md) · [Offline verification](reports/verify.py) · [Download the interactive dashboard](charts/pr4/study-03.html)
