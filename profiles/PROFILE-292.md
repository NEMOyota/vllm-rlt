# #292 · Dispatching a pass and reusing Decode inputs

**C** #257 · **D0** #292 default · **D** #292 striped

Two H100 SXM GPUs, Inkling-2 Mini VarLoop, TP2, three Core passes, 3,072 KV blocks. [Measurements and scope](METHODS.md) · [Measurement protocol](REPRODUCE.md) · [Source trace index](tables/sources.csv).

Each pass still goes through the scheduler. This PR lets the worker execute and sample in one RPC, then reuse prepared inputs across compatible Decode Core passes. Eligible launches pick that path automatically. On H100 SXM TP2 the automatic path reached **172.29 tok/s at C1 128/128** (+24.6% over #257) and **284.48 tok/s at Mixed C8** (+11.9%). Reply rotation is a separate opt-in. Its value depends on the workload.

## Unprofiled serving

![Current H100 TP2 comparisons](charts/PR-292-performance.png)

| Workload | C tok/s | D0 tok/s | D tok/s | D0 vs C | D vs D0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · 128/128 | 138.29 | 172.29 | 181.68 | +24.6% | +5.5% |
| C1 · 4096/128 | 115.97 | 139.53 | 144.32 | +20.3% | +3.4% |
| C1 · 1024/512 | 139.46 | 175.18 | 184.69 | +25.6% | +5.4% |
| Variable C8 | 633.28 | 643.39 | 672.17 | +1.6% | +4.5% |
| Mixed C8 | 254.13 | 284.48 | 297.20 | +11.9% | +4.5% |
| Dynamic C128 | 3,226.87 | 3,184.31 | 3,265.69 | −1.3% | +2.6% |

Latency entries show P50 / P95 in milliseconds. Each entry is the median of the three corresponding window values after warmup. A change is relative to the arm named in its column. All services handled the same input IDs. All completed requests count toward throughput. ITL excludes streams with multiple token IDs in any one event.

| Workload | Arm | Output tok/s | TTFT | TPOT | ITL | E2E | ITL coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · 128/128 | C | 138.29 | 30.06 / 31.23 | 7.05 / 7.21 | 7.02 / 8.14 | 926.25 / 946.06 | 24 / 24 |
| C1 · 128/128 | D0 | 172.29 | 28.54 / 31.91 | 5.61 / 5.74 | 5.46 / 6.73 | 741.66 / 758.21 | 24 / 24 |
| C1 · 128/128 | D | 181.68 | 28.65 / 29.72 | 5.32 / 5.34 | 5.27 / 5.68 | 705.31 / 707.45 | 24 / 24 |
| C1 · 4096/128 | C | 115.97 | 204.53 / 207.97 | 7.07 / 7.12 | 7.02 / 8.12 | 1,101.51 / 1,110.46 | 12 / 12 |
| C1 · 4096/128 | D0 | 139.53 | 205.48 / 208.97 | 5.61 / 5.66 | 5.48 / 6.51 | 917.92 / 922.57 | 12 / 12 |
| C1 · 4096/128 | D | 144.32 | 204.36 / 206.66 | 5.38 / 5.40 | 5.34 / 5.72 | 887.34 / 892.46 | 12 / 12 |
| C1 · 1024/512 | C | 139.46 | 58.37 / 58.64 | 7.08 / 7.08 | 7.05 / 8.14 | 3,675.52 / 3,676.67 | 9 / 9 |
| C1 · 1024/512 | D0 | 175.18 | 59.18 / 61.58 | 5.61 / 5.64 | 5.45 / 6.63 | 2,927.78 / 2,940.05 | 9 / 9 |
| C1 · 1024/512 | D | 184.69 | 58.07 / 58.96 | 5.30 / 5.34 | 5.29 / 5.68 | 2,767.96 / 2,785.65 | 9 / 9 |
| Variable C8 | C | 633.28 | 62.62 / 80.54 | 9.10 / 10.76 | 7.66 / 18.96 | 197.86 / 210.94 | 96 / 96 |
| Variable C8 | D0 | 643.39 | 57.23 / 84.65 | 8.79 / 10.71 | 7.19 / 24.17 | 193.67 / 212.97 | 96 / 96 |
| Variable C8 | D | 672.17 | 61.54 / 77.39 | 8.38 / 10.00 | 7.11 / 18.12 | 186.87 / 198.17 | 96 / 96 |
| Mixed C8 | C | 254.13 | 367.97 / 456.54 | 11.68 / 31.67 | 7.54 / 32.84 | 667.73 / 1,206.36 | 24 / 24 |
| Mixed C8 | D0 | 284.48 | 234.68 / 410.93 | 12.55 / 30.31 | 7.00 / 36.48 | 626.75 / 1,092.23 | 24 / 24 |
| Mixed C8 | D | 297.20 | 126.87 / 424.13 | 12.31 / 33.34 | 6.93 / 32.77 | 607.04 / 1,062.78 | 24 / 24 |
| Dynamic C128 | C | 3,226.87 | 230.08 / 354.48 | 19.62 / 30.20 | 13.01 / 63.55 | 624.86 / 725.71 | 384 / 384 |
| Dynamic C128 | D0 | 3,184.31 | 262.99 / 373.39 | 18.55 / 28.46 | 10.45 / 64.41 | 605.15 / 745.98 | 384 / 384 |
| Dynamic C128 | D | 3,265.69 | 247.52 / 367.23 | 19.08 / 28.61 | 11.57 / 63.28 | 602.42 / 725.33 | 384 / 384 |

All 165 paired generations outside Dynamic C128 matched per comparison. Differences in Dynamic C128 were C vs D0 31/384, D0 vs D 33/384, C vs D 35/384. Those are sequence comparisons on fixed prompts. The first differing token alone cannot establish the cause. [Generated sequence pairs](tables/sequences.csv) · [First mismatches](tables/divergences.csv) · [Individual windows including warmups](tables/windows.csv) · [All paired metrics](tables/pairs.csv).

## Startup and actual execution

| Arm | Commit | Ready s | Graphs / rank | Blocks | KV tokens | MiB R0 / R1 | Keys | JIT s R0 / R1 | Warnings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 15e8560 | 70.19 | 160 | 3072 | 13919 | 16291 / 16291 | not reported | 0.0 / 0.0 | 4 |
| D0 | bf81f8d | 71.21 | 160 | 3072 | 13919 | 16291 / 16291 | not reported | 0.0 / 0.0 | 4 |
| D | bf81f8d | 70.18 | 160 | 3072 | 13919 | 16291 / 16291 | not reported | 0.0 / 0.0 | 4 |

The reported memory is the post-run device reading. It includes the process and CUDA runtime. The native JIT registry was enabled in all arms. A missing key count means no matching log record. The two ranks warm up concurrently. B ran first on the shared machine. The [timestamp audit](tables/jit-warnings.csv) separates warning times from measured windows to the resolution of the service log.

| Workload | Arm | Forwards | FULL | PW | Padded FULL | Padded PW | Eager / miss | Core reuse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 / 128 | C | 640 | 635 | 5 | 0 | 0 | 0 | 0 |
| 128 / 128 | D0 | 640 | 635 | 5 | 0 | 0 | 0 | 381 |
| 128 / 128 | D | 640 | 635 | 5 | 0 | 0 | 0 | 381 |
| 4096 / 128 | C | 675 | 635 | 40 | 0 | 0 | 0 | 0 |
| 4096 / 128 | D0 | 675 | 635 | 40 | 0 | 0 | 0 | 381 |
| 4096 / 128 | D | 675 | 635 | 40 | 0 | 0 | 0 | 381 |
| Variable C8 | C | 368 | 308 | 60 | 16 | 40 | 0 | 0 |
| Variable C8 | D0 | 368 | 308 | 60 | 22 | 40 | 0 | 172 |
| Variable C8 | D | 368 | 308 | 60 | 16 | 45 | 0 | 172 |
| Mixed C8 | C | 724 | 638 | 86 | 185 | 13 | 0 | 0 |
| Mixed C8 | D0 | 722 | 632 | 90 | 191 | 24 | 0 | 371 |
| Mixed C8 | D | 722 | 637 | 85 | 171 | 33 | 0 | 373 |

PW denotes PIECEWISE. The padded columns are subsets of their respective successful replay counts. Each line counts logical forwards once after matching both ranks. Dynamic C8 diagnostics used the same input waves but ran separately from the timing windows. The batch sequences can change. See [live and physical widths](tables/widths.csv), [rank agreement and routes](tables/paths.csv), [RPC senders](tables/rpc.csv), [host call times](tables/rpc-timing.csv), [per-pass reply metadata](tables/rpc-steps.csv) and [tensor types](tables/types.csv).

![Change in actual execution](charts/PR-292-focus.png)

## Reading the traces

The lighter trace supplies timing. The second pass records shapes, Python stacks and memory events. They are different executions. The timeline aligns each service to client send, and the zoom aligns both services to the scheduler consuming the last sampling reply of prefill. Each pair uses one scale across both panels. The Coda-to-Core marker includes useful Prelude work and host delays. Triggering these views adds overhead, so all performance comparisons above use unprofiled service windows.

Times in the phase tables are in milliseconds. Submit covers the engine’s execute call. The separate RPC table times both dispatch calls where present. It also reports elapsed time from the last RPC return until the scheduler consumes that result, which includes execution and queue residence. Worker is the total annotated host range. Graph API and kernel counts show rank 0 / rank 1. Other rank-specific times are arithmetic means of the two measurements, including kernel union, cumulative copy time and host synchronization. Uncovered time is the portion of the phase's attributed GPU span with no correlated worker activity. Other work may execute there. Sync, worker and GPU time can overlap.

The handoff tables give host times in ms from client send. The receipt and commit are for the final prefill sample. The GPU column is the interval in ms from the last mapped Coda kernel ending to the first Core 0 kernel starting, per rank. The last two columns report P95 absolute rank skew in µs for Decode worker entry and the first graph launch of a pass. A row with simultaneous activity on both devices does not by itself establish load balance.

## C1 · 128/128

With ordinary replies, all 381 Decode Core passes reused their inputs while the scheduler still issued 640 steps. Cumulative time in the instrumented collective RPC calls fell from **47.02 to 28.08 ms**. Rank 0 uncovered Decode time fell from about **570 to 351 ms**. Its host synchronization increased from 7 to 87 ms, a cost visible in the trace.

Rank 1 spent 284.66 → 208.44 ms in `allReduceConvMixKernel` and 247.79 → 111.20 ms in the recorded FlashInfer one-shot AllReduce fusion kernel. The call counts were unchanged at 6,096 and 127. A collective can include waiting for its peer. These timings are consistent with less skew and cannot measure wire time independently. The RPC change, serialization and input reuse were tested together. Their individual time savings remain unresolved.

| Arm | Dispatch | Total RPCs | Reused Core | Prefill FULL | Prefill PW | Decode FULL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C | `execute_model` × 640 + `sample_tokens` × 640 | 1280 | 0 | 0 | 5 | 635 |
| D0 | `execute_loop_step` × 640 | 640 | 381 | 0 | 5 | 635 |
| D | `execute_loop_receipt` × 254 + `execute_loop_step` × 386 | 640 | 381 | 0 | 5 | 635 |

| Arm | Phase | Passes | Submit | Worker | Graph API | Kernels | Kernel ms | Copies | Sync | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Prefill | 5 | 0.628 | 26.488 | 53 / 53 | 1004 / 1004 | 16.399 | 0.018 | 0.050 | 10.039 |
| C | Decode | 635 | 35.454 | 785.119 | 635 / 635 | 120793 / 120793 | 873.810 | 1.850 | 5.181 | 328.220 |
| D0 | Prefill | 5 | 0.831 | 25.599 | 53 / 53 | 1004 / 1004 | 16.691 | 0.018 | 0.053 | 9.040 |
| D0 | Decode | 635 | 29.864 | 659.164 | 635 / 635 | 120793 / 120793 | 768.115 | 1.907 | 43.911 | 217.592 |
| D | Prefill | 5 | 0.684 | 50.687 | 53 / 53 | 1004 / 1004 | 21.606 | 0.018 | 0.069 | 28.249 |
| D | Decode | 635 | 31.388 | 673.367 | 635 / 635 | 120793 / 120793 | 740.500 | 1.898 | 25.590 | 190.203 |

| Change | Phase | Δ submit | Δ worker | Δ kernels | Δ uncovered | Δ span | Δ sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C → D0 | Prefill | +0.203 | -0.889 | +0.292 | -0.999 | -0.707 | +0.002 |
| C → D0 | Decode | -5.590 | -125.955 | -105.696 | -110.628 | -216.267 | +38.730 |
| D0 → D | Prefill | -0.146 | +25.089 | +4.915 | +19.209 | +24.124 | +0.016 |
| D0 → D | Decode | +1.524 | +14.203 | -27.615 | -27.389 | -55.022 | -18.321 |
| C → D | Prefill | +0.056 | +24.199 | +5.207 | +18.210 | +23.417 | +0.019 |
| C → D | Decode | -4.067 | -111.752 | -133.310 | -138.017 | -271.289 | +20.408 |

| Arm | Receipt | Commit end | Prelude MP | Core 0 MP | Receipt to Prelude µs | GPU Coda → Core 0 | Worker skew µs | Graph skew µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 45.142 | 45.184 | 46.515 | 46.808 | 1,373.3 | 12.810 / 12.103 | 1,921.0 | 2,493.0 |
| D0 | 42.405 | 42.442 | 43.744 | 43.980 | 1,338.6 | 12.819 / 12.297 | 1,428.2 | 1,930.2 |
| D | 73.750 | 73.791 | 75.109 | 75.366 | 1,358.5 | 15.653 / 15.044 | 1,472.1 | 1,549.2 |

[Ops excerpt for all six services](tables/W1-ops-all.json.gz) · [Stacks and memory run excerpt](tables/W1-full-all.json.gz) · [Original recording IDs](tables/sources.csv). Each excerpt keeps the handoff slice. Open the gzip file in a local Perfetto viewer.

#### #257 → #292 default

![Full request for #257 → #292 default, C1 · 128/128](charts/292/C-D0-W1-request.png)

![First decode for #257 → #292 default, C1 · 128/128](charts/292/C-D0-W1-handoff.png)

#### #292 default → #292 striped

![Full request for #292 default → #292 striped, C1 · 128/128](charts/292/D0-D-W1-request.png)

![First decode for #292 default → #292 striped, C1 · 128/128](charts/292/D0-D-W1-handoff.png)

#### #257 → #292 striped

![Full request for #257 → #292 striped, C1 · 128/128](charts/292/C-D-W1-request.png)

![First decode for #257 → #292 striped, C1 · 128/128](charts/292/C-D-W1-handoff.png)

<details>
<summary>Trace checks and allocation activity</summary>

| Arm | Rank | Shapes | Python frames | Memory events | GPU alloc | GPU free | Allocated MiB | Ops linked | Unlinked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0 | 64529 | 1209465 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 27.47 |
| C | 1 | 64529 | 3348774 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 28.47 |
| D0 | 0 | 54242 | 854356 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 27.37 |
| D0 | 1 | 54242 | 2392732 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 26.74 |
| D | 0 | 54242 | 1128678 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 28.88 |
| D | 1 | 54242 | 1195106 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 26.86 |

Allocated MiB sums positive GPU allocation events. Pool reuse and frees affect actual memory usage. The final two columns refer to correlation coverage and the sum of unassigned kernel durations in the lighter trace. The other columns come from the heavier run.

</details>

## C1 · 4096/128

Forty prefill passes and 635 decode passes produce 1,350 calls on C and 675 with the loop executor. The summed duration of instrumented RPC calls fell from 45.51 to 32.81 ms with ordinary replies. The 381 reused Core inputs were all during Decode. Indexing eight chunks still takes work, and the change does not eliminate model execution in prefill.

| Arm | Dispatch | Total RPCs | Reused Core | Prefill FULL | Prefill PW | Decode FULL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C | `execute_model` × 675 + `sample_tokens` × 675 | 1350 | 0 | 0 | 40 | 635 |
| D0 | `execute_loop_step` × 675 | 675 | 381 | 0 | 40 | 635 |
| D | `execute_loop_receipt` × 254 + `execute_loop_step` × 421 | 675 | 381 | 0 | 40 | 635 |

| Arm | Phase | Passes | Submit | Worker | Graph API | Kernels | Kernel ms | Copies | Sync | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Prefill | 40 | 2.781 | 188.426 | 424 / 424 | 9240 / 9240 | 195.651 | 0.317 | 5.554 | 20.829 |
| C | Decode | 635 | 32.713 | 772.603 | 635 / 635 | 120793 / 120793 | 863.759 | 1.840 | 5.144 | 309.299 |
| D0 | Prefill | 40 | 4.420 | 184.733 | 424 / 424 | 9240 / 9240 | 190.593 | 0.320 | 9.754 | 15.808 |
| D0 | Decode | 635 | 31.437 | 665.058 | 635 / 635 | 120793 / 120793 | 765.027 | 1.901 | 46.835 | 218.566 |
| D | Prefill | 40 | 2.847 | 184.230 | 424 / 424 | 9240 / 9240 | 188.875 | 0.321 | 11.385 | 14.212 |
| D | Decode | 635 | 33.421 | 662.228 | 635 / 635 | 120793 / 120793 | 733.007 | 1.903 | 30.559 | 178.196 |

| Change | Phase | Δ submit | Δ worker | Δ kernels | Δ uncovered | Δ span | Δ sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C → D0 | Prefill | +1.638 | -3.693 | -5.058 | -5.022 | -10.078 | +4.200 |
| C → D0 | Decode | -1.276 | -107.545 | -98.733 | -90.734 | -189.404 | +41.691 |
| D0 → D | Prefill | -1.573 | -0.503 | -1.718 | -1.596 | -3.313 | +1.631 |
| D0 → D | Decode | +1.983 | -2.830 | -32.020 | -40.370 | -72.384 | -16.277 |
| C → D | Prefill | +0.065 | -4.197 | -6.776 | -6.617 | -13.391 | +5.831 |
| C → D | Decode | +0.707 | -110.375 | -130.752 | -131.103 | -261.789 | +25.414 |

| Arm | Receipt | Commit end | Prelude MP | Core 0 MP | Receipt to Prelude µs | GPU Coda → Core 0 | Worker skew µs | Graph skew µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 231.743 | 231.764 | 233.217 | 233.398 | 1,473.7 | 5.528 / 4.652 | 1,845.5 | 2,203.7 |
| D0 | 220.403 | 220.428 | 221.889 | 222.049 | 1,486.0 | 5.033 / 4.625 | 1,352.9 | 1,784.6 |
| D | 218.130 | 218.155 | 219.627 | 219.790 | 1,497.4 | 4.631 / 5.095 | 1,292.4 | 1,390.1 |

[Ops excerpt for all six services](tables/W3-ops-all.json.gz) · [Stacks and memory run excerpt](tables/W3-full-all.json.gz) · [Original recording IDs](tables/sources.csv). Each excerpt keeps the handoff slice. Open the gzip file in a local Perfetto viewer.

#### #257 → #292 default

![Full request for #257 → #292 default, C1 · 4096/128](charts/292/C-D0-W3-request.png)

![First decode for #257 → #292 default, C1 · 4096/128](charts/292/C-D0-W3-handoff.png)

#### #292 default → #292 striped

![Full request for #292 default → #292 striped, C1 · 4096/128](charts/292/D0-D-W3-request.png)

![First decode for #292 default → #292 striped, C1 · 4096/128](charts/292/D0-D-W3-handoff.png)

#### #257 → #292 striped

![Full request for #257 → #292 striped, C1 · 4096/128](charts/292/C-D-W3-request.png)

![First decode for #257 → #292 striped, C1 · 4096/128](charts/292/C-D-W3-handoff.png)

<details>
<summary>Trace checks and allocation activity</summary>

| Arm | Rank | Shapes | Python frames | Memory events | GPU alloc | GPU free | Allocated MiB | Ops linked | Unlinked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0 | 90946 | 1458692 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 29.07 |
| C | 1 | 90946 | 3443752 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 28.94 |
| D0 | 0 | 80659 | 1058176 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 28.86 |
| D0 | 1 | 80659 | 2412700 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 28.25 |
| D | 0 | 80659 | 1027041 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 30.52 |
| D | 1 | 80659 | 1549147 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 27.95 |

Allocated MiB sums positive GPU allocation events. Pool reuse and frees affect actual memory usage. The final two columns refer to correlation coverage and the sum of unassigned kernel durations in the lighter trace. The other columns come from the heavier run.

</details>

## Further evidence

[Phase and rank totals](tables/phase.csv) · [Duration deltas](tables/timing-delta.csv) · [Rank skew](tables/skew.csv) · [Schedule, RPC and kernels by pass](tables/passes.csv) · [Kernel breakdown](tables/kernels.csv) · [Shape and stack counts](tables/full-detail.csv) · [Profiler metadata](tables/full.csv) · [Timing anchors](tables/timeline.csv) · [First decode by rank](tables/boundary.csv) · [Transition deltas](tables/transition-delta.csv).

The 1,024/512 row is an unprofiled workload. This study has no matching 1,024/512 CPU/GPU timeline. The two paired shapes cannot establish a cause for that result or for dynamic batching tails. AI assistance was used to collect, analyze and present the measurements.
