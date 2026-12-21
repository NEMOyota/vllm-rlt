# Inkling TP · Merge Review Guide

[中文](MERGE-REVIEW.zh-CN.md) · [Commits and diffs](reports/STATUS.md) · [All studies](README.md)

## Overview & Review Order

For Inkling TP, #257 pads shrinking batches for replay across ranks. #292 cuts worker RPCs and reuses Core inputs between passes. #293 adds short-prompt FULL prefill and layout-aware JIT warmup. #294 overlaps the first decode Prelude with sampling and prioritizes admitted requests.

On TP2 W4, throughput (native → first three PRs → all four) reached **193 → 431 → 510 tok/s**. TTFT P95 fell **19.45 → 8.67 → 6.76 s**.

I’d merge **#257 first**. #292 and #293 depend only on #257, so review can proceed in parallel. I kept **#294 in Draft** to settle defaults.

<a id="what-changes-for-an-existing-server"></a>

## What Each PR Does, Default Impact & Key Gain

| PR | Where time goes | Same launch after upgrade | Measured gain and trade-off |
|---|---|---|---|
| [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) | Exact-width misses force eager execution. | Eligible graph runs pad FULL decode and PIECEWISE prefill or mixed batches. Eager stays unchanged. | [Variable C8](profiles/PROFILE-257.md) gained **68.4%** (376→633 tok/s) at 160 graphs/rank. Serial 4096/128 lost 1.4%. |
| [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) | Two RPCs per pass, repeated Core setup. | When the RLT CLI picks local MP for eligible async Inkling TP, it fuses RPCs and reuses FULL decode inputs. Explicit `mp` keeps native dispatch. | [C1 128/128](profiles/PROFILE-292.md) gained **24.6%** over #257 (138→172 tok/s), halving RPCs. Variable C8 ITL P95 rose from 18.96 to 24.17 ms. |
| [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) | PIECEWISE launch overhead on short prompts. | Layout-aware warmup follows `enable_jit_warmup`. Auto routes to FULL only with configured capacities. | [128-token TTFT P50](profiles/PROFILE-293.md) fell from 30.06 ms on #257 to 29.58 with warmup and **23.43** with FULL (+62 MiB/GPU). |
| [#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) | First decode stalls and interrupted prefills. | Only eligible async FCFS Inkling defaults to G2. Sync, priority and other models are unchanged. | In [serial 128/128](PR4-PROFILING.md) the median first-to-second token gap fell from 8.66 to **5.15 ms**. Queued short prompts can wait longer. |

I kept reply rotation opt-in because it cut Variable C8 ITL P95 to 18.12 ms but raised Mixed C8 TPOT P95 from 30.31 to 33.34 ms. FULL prefill stays opt-in given the extra memory and higher Variable C8 ITL P95 (17.85→25.71 ms versus warmup alone).

<details>
<summary>Safety checks before execution</summary>

- #292 rebuilds inputs if request order, slots, positions, block ownership or graph width changes. Each pass keeps its own KV.
- #293 checks both token and request limits, retaining normal dispatch for later chunks and mixed batches.
- #294 overlaps only the first decode Prelude with sampling. Core 0 waits for token commit. [Eligibility rules](PR4-LOCAL.md#what-the-settings-mean)

</details>

<details>
<summary>Joint launch settings and overrides</summary>

I added PIECEWISE 72 separately to the [graph configuration](tools/pr4/README.md#runtime).

~~~bash
--distributed-executor-backend vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor
--kernel-config '{"enable_jit_warmup":true}'
--additional-config '{"rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}'
~~~

For #294, set `rlt_inkling_scheduling` in JSON to `lookahead` (G1), `running_first` (G2) or `shared_prefill` (G3). Explicit `legacy` or `"default"` restores the original policy. [Launches](profiles/repro/launches.json)

</details>

## Combined Results vs Native vLLM

I tested [F (`61466c5`, #257 + #292 + #293) and G2 (`48cb5a0`, F + #294)](tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch) with the explicit settings above on two H100 SXMs, Inkling-2 Mini VarLoop, BF16, three Core passes and 3,072 KV blocks.

| [W1–W7](reports/W1-W7.md) · output tok/s and TTFT P95 | Native | F | G2 |
|---|---:|---:|---:|
| W1 · 128/128 · C1×64 | 172.17 / 35.95 ms | 179.54 / 30.79 ms | 179.62 / 31.21 ms |
| W4 · 4096/128 · C32×64 | 192.56 / 19.45 s | 430.87 / 8.67 s | 510.00 / 6.76 s |
| Cases clearing all five thresholds | Reference | **14/14** | **14/14** |

![F and G2 vs native across W1–W7](reports/tp2-w1-w7-en.svg)

**[TP4 heatmap](reports/tp4-joint-en.png).** With reply rotation, F and G2 cleared [19/20 checks each](reports/TP4-JOINT.md). G2 delivered **2.50×** native throughput on W4. Both missed W1 TPOT P95 (5.57/5.67 ms vs 4.77 ms native).

## Review Focus: #257 Contracts & #294 Default Policy

**#257 · Can every rank safely replay the same graph?** [Review threads, code and tests](reports/257-REVIEW.md)

- **Isolation.** When five requests replay an eight-row graph, padding cannot write request KV, update Short Conv history or enter sampling.
- **Classification.** The worker uses `step.spans` to pick FULL by row for uniform decode and PIECEWISE by token count for prefill and mixed batches, including one-token prefill tails. Direct Core spans must agree on pass and `last_core`.
- **Agreement.** The TP CPU group intersects captures once at startup by mode, operation, pass and layout. All ranks fall back to eager together without a match. Once selected, even exact hits require group shutdown on binding or replay failure.
- **Eligibility.** I require independent per-pass KV, masked attention and Short Conv slots, and monitored MP. A CPU test protects DP-synchronized width 3 from padding to 4. `LoopWorker` requires DP=PP=1, so I need the [DP2 reproducer](reports/257-REVIEW.md#what-remains-open) for end-to-end verification.

**#294 · Should G1 or G2 be the default?** G2 adds running-first to G1’s lookahead. On TP2 it beat F in throughput 14/14 times (median +1.31%). TTFT P95 rose in four cases and ITL P95 in eight.

![Scheduling effects relative to F](reports/scheduling-en.png)

With **3,072 blocks**, G2 improved TTFT P95 in 3/4 ShareGPT cases. Short TTFT P95 rose about 9–13 ms on Mixed C8, `one-long` and `refill-short`. In the backlog below it rose 6.3% while both groups improved E2E P95. [Staggered arrivals](QUALIFICATION.md#which-policy-helped-which-users) cost more (153→414 ms), though G3’s shared prefill budget brought it down to 270 ms.

| [11 long + 5 short](QUALIFICATION.md#did-the-original-backlog-penalty-repeat) · short TTFT P95 (ms) | F | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| 3,072 blocks · forward | 2,066 | 1,814 | 2,196 | 2,432 |
| 1,536 blocks · forward | 434 | 431 | 2,251 | 2,266 |
| 1,536 blocks · reverse service order | 350 | 430 | 2,319 | 2,341 |

Halving KV left G2 near 2.2 s. The **5.2×** gap came mainly from F admitting later arrivals ahead of [9/16 requests](QUALIFICATION.md#why-the-queue-matters). G2 kept arrival order ([18/132 overtaken on F vs 0/132 on G2 overall](data/pr4/opportunities.csv)). G2 reserves promotion after 16 dispatches for admitted work, and its aging rules alone reproduced [18/18 G2 schedules on CPU](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue).

Against F, G2 reduced long-request E2E P95 in 12/12 scenarios and G1 reduced short-request TTFT P95 in 11/12. **If you prefer protecting interactive traffic by default, I can switch #294 from G2 to G1 before marking it Ready.**

## Verification, Limits & CI

- **[RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236).** F and G2 each cleared 95% on 70/70 three-round medians, with [five individual TPOT P95 misses](reports/W1-W7.md#thresholds-and-individual-rounds). W6/W7 use newly frozen public ShareGPT prompts.
- **State.** With matched layouts [#257](data/padding/correctness.json) reproduced 2,136 token IDs and selected logprobs across 89 targets, preserving 288 guarded pages. [#294](data/pr4/releases.csv) released resources for all 528 audited requests.
- **Free generation.** F and G2 differed on 1,559/3,144 pairs. [Within-service differences](QUALIFICATION.md#output-behavior-and-evidence-limits) totaled 1,451/3,144 on native, 1,504/3,144 on F and 1,097/3,144 on G2. I can investigate [20 disagreements](data/pr4/repeat-differences.csv) among 433 stable positions.
- **Scope.** [#257 alone on TP4](README.md#four-gpu-check) reached 73.6–80.9% of native and saved 880 MiB/GPU over dense capture. The joint run used more KV. [65/72-token TTFT](LIMITATIONS.md) trailed native on TP2.
- **[CI](reports/STATUS.md).** Docs passed, but missing `torchvision` blocked all four CPU jobs. I also found an existing CPU test calling CUDA. I’ll rerun after the upstream fix.
