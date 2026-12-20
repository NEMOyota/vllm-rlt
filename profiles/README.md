# How much does each TP change contribute?

[Maintainer briefing](../MERGE-REVIEW.md) · [中文汇报](../MERGE-REVIEW.zh-CN.md) · [Six configurations](METHODS.md) · [Measurements](tables/medians.csv) · [Protocol](REPRODUCE.md)

**Each of the three changes helps a different part of a request.** Padding pays off as a batch shrinks. The async executor helps even when one request already fits a graph. The extra prefill graphs mainly shorten the wait before the first token.

These are matched tests of the submitted heads on two H100 SXMs. We measured six services on the same six workloads, three windows each, with 3,294 successful requests. No timed service ran a profiler. We measured native vLLM separately in [W1–W7](../reports/W1-W7.md).

| Change | Compare | Strongest evidence for the mechanism | Cost or limit |
|---|---|---|---|
| [#257 · Graph padding](PROFILE-257.md) | Plugin2 → #257 | Variable C8 throughput 375.97 → 633.28 tok/s. In the diagnostic wave, 71/353 passes ran without a graph before padding and 0/368 after. | With one 4,096-token prompt at a time, throughput fell 1.4%. |
| [#292 · Automatic executor](PROFILE-292.md) | #257 → #292, backend omitted | On 128/128, 1,280 → 640 worker RPCs. TPOT P95 fell from 7.21 to 5.74 ms. All 381 decode Core passes reused prepared inputs. | Variable C8 ITL P95 rose from 18.96 to 24.17 ms. |
| [#292 · Rotate replies](PROFILE-292.md) | Automatic → explicit striped | At 128/128 throughput rose a further 5.5%. Variable C8 ITL P95 was 18.12 ms. | Optional. All three windows share one server per arm. |
| [#293 · JIT registration](PROFILE-293.md) | #257 → #293, capacities omitted | 73 keys per rank. Four warnings in #257 warmup waves and none on either #293 arm. | No timed window in these three arms logged a warning. Cache state varied by start order. |
| [#293 · FULL prefill](PROFILE-293.md) | #293 without → with five capacities | For a 128-token prompt, 53 → 5 prefill graph launches per rank. Median TTFT fell from 29.58 to 23.43 ms. | +62 MiB per GPU after the run. Variable C8 ITL P95 rose from 17.85 to 25.71 ms. |

## Read the traces

Each linked report includes the full-request CPU/GPU timeline, the first-decode close-up for both ranks, and the trace coverage. The wide plot aligns at HTTP send. The close-up aligns to the scheduler consuming the last prefill sampling reply. Full instrumentation changes the timing, so the plots use the lighter capture.

| One request | Operator capture | Separate shapes, stacks and memory capture |
|---|---|---|
| 128 input, 128 output | [All six configurations](tables/W1-ops-all.json.gz) | [All six configurations](tables/W1-full-all.json.gz) |
| 4,096 input, 128 output | [All six configurations](tables/W3-ops-all.json.gz) | [All six configurations](tables/W3-full-all.json.gz) |

The downloads are aligned excerpts for a trace viewer. The [48 file hashes](tables/sources.csv) identify the full recordings in the original archives. [#294 has a separate paired comparison](../PR4-PROFILING.md) on the combined stack.

[All timing waves](tables/windows.csv) · [Per-request timings and output hashes](tables/requests.csv) · [Graph paths](tables/paths.csv) · [Device and startup data](tables/startup.csv) · [RPCs](tables/rpc.csv) · [Rank timing](tables/skew.csv) · [Kernel activity](tables/kernels.csv)
