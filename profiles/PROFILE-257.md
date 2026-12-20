# #257 · TP graph padding

**B** Plugin2 · **C** #257

Two H100 SXM GPUs, Inkling-2 Mini VarLoop, TP2, three Core passes, 3,072 KV blocks. [Measurements and scope](METHODS.md) · [Measurement protocol](REPRODUCE.md) · [Source trace index](tables/sources.csv).

A separate TP2 follow-up checked the execution path. In a Mixed C8 diagnostic wave, **180 of 722** upstream forwards ran without graph replay. With padding, **198 of 724** used a larger bucket and every forward replayed. Single-request decode already had an exact width-one graph on both builds.

## Unprofiled serving

![Current H100 TP2 comparisons](charts/PR-257-performance.png)

| Workload | B tok/s | C tok/s | C vs B |
| --- | ---: | ---: | ---: |
| C1 · 128/128 | 136.13 | 138.29 | +1.6% |
| C1 · 4096/128 | 117.61 | 115.97 | −1.4% |
| C1 · 1024/512 | 138.27 | 139.46 | +0.9% |
| Variable C8 | 375.97 | 633.28 | +68.4% |
| Mixed C8 | 105.53 | 254.13 | +140.8% |
| Dynamic C128 | 1,161.27 | 3,226.87 | +177.9% |

Latency entries show P50 / P95 in milliseconds. Each entry is the median of the three corresponding window values after warmup. A change is relative to the arm named in its column. All services handled the same input IDs. All completed requests count toward throughput. ITL excludes streams with multiple token IDs in any one event.

| Workload | Arm | Output tok/s | TTFT | TPOT | ITL | E2E | ITL coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · 128/128 | B | 136.13 | 32.41 / 34.94 | 7.12 / 7.27 | 7.08 / 8.12 | 937.65 / 956.83 | 24 / 24 |
| C1 · 128/128 | C | 138.29 | 30.06 / 31.23 | 7.05 / 7.21 | 7.02 / 8.14 | 926.25 / 946.06 | 24 / 24 |
| C1 · 4096/128 | B | 117.61 | 207.05 / 209.75 | 7.05 / 7.17 | 7.02 / 8.21 | 1,103.27 / 1,120.20 | 12 / 12 |
| C1 · 4096/128 | C | 115.97 | 204.53 / 207.97 | 7.07 / 7.12 | 7.02 / 8.12 | 1,101.51 / 1,110.46 | 12 / 12 |
| C1 · 1024/512 | B | 138.27 | 60.32 / 64.62 | 7.13 / 7.19 | 7.10 / 8.14 | 3,703.14 / 3,729.92 | 9 / 9 |
| C1 · 1024/512 | C | 139.46 | 58.37 / 58.64 | 7.08 / 7.08 | 7.05 / 8.14 | 3,675.52 / 3,676.67 | 9 / 9 |
| Variable C8 | B | 375.97 | 122.99 / 189.95 | 13.62 / 15.54 | 7.59 / 54.31 | 325.71 / 364.78 | 96 / 96 |
| Variable C8 | C | 633.28 | 62.62 / 80.54 | 9.10 / 10.76 | 7.66 / 18.96 | 197.86 / 210.94 | 96 / 96 |
| Mixed C8 | B | 105.53 | 513.07 / 637.02 | 45.84 / 51.17 | 53.18 / 59.30 | 1,956.08 / 3,189.18 | 24 / 24 |
| Mixed C8 | C | 254.13 | 367.97 / 456.54 | 11.68 / 31.67 | 7.54 / 32.84 | 667.73 / 1,206.36 | 24 / 24 |
| Dynamic C128 | B | 1,161.27 | 273.73 / 449.42 | 56.94 / 64.12 | 57.31 / 94.62 | 1,405.55 / 2,063.34 | 384 / 384 |
| Dynamic C128 | C | 3,226.87 | 230.08 / 354.48 | 19.62 / 30.20 | 13.01 / 63.55 | 624.86 / 725.71 | 384 / 384 |

All 165 paired generations outside Dynamic C128 matched per comparison. Differences in Dynamic C128 were B vs C 30/384. Those are sequence comparisons on fixed prompts. The first differing token alone cannot establish the cause. [Generated sequence pairs](tables/sequences.csv) · [First mismatches](tables/divergences.csv) · [Individual windows including warmups](tables/windows.csv) · [All paired metrics](tables/pairs.csv).

## Startup and actual execution

| Arm | Commit | Ready s | Graphs / rank | Blocks | KV tokens | MiB R0 / R1 | Keys | JIT s R0 / R1 | Warnings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 7a4070d | 241.56 | 160 | 3072 | 13919 | 16291 / 16291 | not reported | 0.0 / 0.0 | 3 |
| C | 15e8560 | 70.19 | 160 | 3072 | 13919 | 16291 / 16291 | not reported | 0.0 / 0.0 | 4 |

The reported memory is the post-run device reading. It includes the process and CUDA runtime. The native JIT registry was enabled in all arms. A missing key count means no matching log record. The two ranks warm up concurrently. B ran first on the shared machine. The [timestamp audit](tables/jit-warnings.csv) separates warning times from measured windows to the resolution of the service log.

| Workload | Arm | Forwards | FULL | PW | Padded FULL | Padded PW | Eager / miss | Core reuse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 / 128 | B | 640 | 635 | 5 | 0 | 0 | 0 | 0 |
| 128 / 128 | C | 640 | 635 | 5 | 0 | 0 | 0 | 0 |
| 4096 / 128 | B | 675 | 635 | 40 | 0 | 0 | 0 | 0 |
| 4096 / 128 | C | 675 | 635 | 40 | 0 | 0 | 0 | 0 |
| Variable C8 | B | 353 | 277 | 5 | 0 | 0 | 71 | 0 |
| Variable C8 | C | 368 | 308 | 60 | 16 | 40 | 0 | 0 |
| Mixed C8 | B | 722 | 466 | 76 | 0 | 0 | 180 | 0 |
| Mixed C8 | C | 724 | 638 | 86 | 185 | 13 | 0 | 0 |

PW denotes PIECEWISE. The padded columns are subsets of their respective successful replay counts. Each line counts logical forwards once after matching both ranks. Dynamic C8 diagnostics used the same input waves but ran separately from the timing windows. The batch sequences can change. See [live and physical widths](tables/widths.csv), [rank agreement and routes](tables/paths.csv), [RPC senders](tables/rpc.csv), [host call times](tables/rpc-timing.csv), [per-pass reply metadata](tables/rpc-steps.csv) and [tensor types](tables/types.csv).

![Change in actual execution](charts/PR-257-focus.png)

## Reading the traces

The lighter trace supplies timing. The second pass records shapes, Python stacks and memory events. They are different executions. The timeline aligns each service to client send, and the zoom aligns both services to the scheduler consuming the last sampling reply of prefill. Each pair uses one scale across both panels. The Coda-to-Core marker includes useful Prelude work and host delays. Triggering these views adds overhead, so all performance comparisons above use unprofiled service windows.

Times in the phase tables are in milliseconds. Submit covers the engine’s execute call. The separate RPC table times both dispatch calls where present. It also reports elapsed time from the last RPC return until the scheduler consumes that result, which includes execution and queue residence. Worker is the total annotated host range. Graph API and kernel counts show rank 0 / rank 1. Other rank-specific times are arithmetic means of the two measurements, including kernel union, cumulative copy time and host synchronization. Uncovered time is the portion of the phase's attributed GPU span with no correlated worker activity. Other work may execute there. Sync, worker and GPU time can overlap.

The handoff tables give host times in ms from client send. The receipt and commit are for the final prefill sample. The GPU column is the interval in ms from the last mapped Coda kernel ending to the first Core 0 kernel starting, per rank. The last two columns report P95 absolute rank skew in µs for Decode worker entry and the first graph launch of a pass. A row with simultaneous activity on both devices does not by itself establish load balance.

## C1 · 128/128

One 128-token chunk uses five PIECEWISE passes. Both arms use 53 CUDA Graph launches on rank 0 for these five logical forwards. Each then uses 635 exact FULL replays for 127 generated-token inputs. No decode width needs padding. The small single-client throughput change is a control for this route. The evidence for additional replay comes from the two dynamic waves above.

| Arm | Dispatch | Total RPCs | Reused Core | Prefill FULL | Prefill PW | Decode FULL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B | `execute_model` × 640 + `sample_tokens` × 640 | 1280 | 0 | 0 | 5 | 635 |
| C | `execute_model` × 640 + `sample_tokens` × 640 | 1280 | 0 | 0 | 5 | 635 |

| Arm | Phase | Passes | Submit | Worker | Graph API | Kernels | Kernel ms | Copies | Sync | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | Prefill | 5 | 1.119 | 26.123 | 53 / 53 | 1004 / 1004 | 16.267 | 0.018 | 0.050 | 9.753 |
| B | Decode | 635 | 34.657 | 761.932 | 635 / 635 | 120793 / 120793 | 857.633 | 1.849 | 10.064 | 322.014 |
| C | Prefill | 5 | 0.628 | 26.488 | 53 / 53 | 1004 / 1004 | 16.399 | 0.018 | 0.050 | 10.039 |
| C | Decode | 635 | 35.454 | 785.119 | 635 / 635 | 120793 / 120793 | 873.810 | 1.850 | 5.181 | 328.220 |

| Change | Phase | Δ submit | Δ worker | Δ kernels | Δ uncovered | Δ span | Δ sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B → C | Prefill | -0.491 | +0.365 | +0.132 | +0.286 | +0.418 | +0.000 |
| B → C | Decode | +0.798 | +23.187 | +16.178 | +6.206 | +22.386 | -4.883 |

| Arm | Receipt | Commit end | Prelude MP | Core 0 MP | Receipt to Prelude µs | GPU Coda → Core 0 | Worker skew µs | Graph skew µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 45.295 | 45.335 | 46.625 | 46.862 | 1,330.0 | 13.229 / 12.182 | 1,957.7 | 2,635.9 |
| C | 45.142 | 45.184 | 46.515 | 46.808 | 1,373.3 | 12.810 / 12.103 | 1,921.0 | 2,493.0 |

[Ops excerpt for all six services](tables/W1-ops-all.json.gz) · [Stacks and memory run excerpt](tables/W1-full-all.json.gz) · [Original recording IDs](tables/sources.csv). Each excerpt keeps the handoff slice. Open the gzip file in a local Perfetto viewer.

#### Plugin2 → #257

![Full request for Plugin2 → #257, C1 · 128/128](charts/257/B-C-W1-request.png)

![First decode for Plugin2 → #257, C1 · 128/128](charts/257/B-C-W1-handoff.png)

<details>
<summary>Trace checks and allocation activity</summary>

| Arm | Rank | Shapes | Python frames | Memory events | GPU alloc | GPU free | Allocated MiB | Ops linked | Unlinked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 0 | 64529 | 1044527 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 26.47 |
| B | 1 | 64529 | 2543101 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 30.31 |
| C | 0 | 64529 | 1209465 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 27.47 |
| C | 1 | 64529 | 3348774 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 28.47 |

Allocated MiB sums positive GPU allocation events. Pool reuse and frees affect actual memory usage. The final two columns refer to correlation coverage and the sum of unassigned kernel durations in the lighter trace. The other columns come from the heavier run.

</details>

## C1 · 4096/128

The 4,096-token prompt fills eight 512-token chunks. The two builds have the same 40 PIECEWISE prefill passes, 424 graph launches on rank 0 and 635 exact FULL decode replays. There is no added replay coverage on this request. Throughput fell from 117.61 to 115.97 tok/s. One instrumented request cannot identify the cause of a 1.4% difference between service medians.

| Arm | Dispatch | Total RPCs | Reused Core | Prefill FULL | Prefill PW | Decode FULL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B | `execute_model` × 675 + `sample_tokens` × 675 | 1350 | 0 | 0 | 40 | 635 |
| C | `execute_model` × 675 + `sample_tokens` × 675 | 1350 | 0 | 0 | 40 | 635 |

| Arm | Phase | Passes | Submit | Worker | Graph API | Kernels | Kernel ms | Copies | Sync | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | Prefill | 40 | 4.766 | 190.415 | 424 / 424 | 9240 / 9240 | 196.879 | 0.320 | 7.094 | 21.278 |
| B | Decode | 635 | 35.811 | 761.836 | 635 / 635 | 120793 / 120793 | 859.326 | 1.849 | 11.168 | 292.860 |
| C | Prefill | 40 | 2.781 | 188.426 | 424 / 424 | 9240 / 9240 | 195.651 | 0.317 | 5.554 | 20.829 |
| C | Decode | 635 | 32.713 | 772.603 | 635 / 635 | 120793 / 120793 | 863.759 | 1.840 | 5.144 | 309.299 |

| Change | Phase | Δ submit | Δ worker | Δ kernels | Δ uncovered | Δ span | Δ sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B → C | Prefill | -1.985 | -1.989 | -1.228 | -0.448 | -1.680 | -1.540 |
| B → C | Decode | -3.098 | +10.767 | +4.433 | +16.440 | +20.864 | -6.023 |

| Arm | Receipt | Commit end | Prelude MP | Core 0 MP | Receipt to Prelude µs | GPU Coda → Core 0 | Worker skew µs | Graph skew µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 235.539 | 235.571 | 237.049 | 237.236 | 1,509.7 | 5.435 / 4.869 | 1,953.4 | 2,598.8 |
| C | 231.743 | 231.764 | 233.217 | 233.398 | 1,473.7 | 5.528 / 4.652 | 1,845.5 | 2,203.7 |

[Ops excerpt for all six services](tables/W3-ops-all.json.gz) · [Stacks and memory run excerpt](tables/W3-full-all.json.gz) · [Original recording IDs](tables/sources.csv). Each excerpt keeps the handoff slice. Open the gzip file in a local Perfetto viewer.

#### Plugin2 → #257

![Full request for Plugin2 → #257, C1 · 4096/128](charts/257/B-C-W3-request.png)

![First decode for Plugin2 → #257, C1 · 4096/128](charts/257/B-C-W3-handoff.png)

<details>
<summary>Trace checks and allocation activity</summary>

| Arm | Rank | Shapes | Python frames | Memory events | GPU alloc | GPU free | Allocated MiB | Ops linked | Unlinked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 0 | 90946 | 4131866 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 27.84 |
| B | 1 | 90946 | 6755067 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 30.13 |
| C | 0 | 90946 | 1458692 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 29.07 |
| C | 1 | 90946 | 3443752 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 28.94 |

Allocated MiB sums positive GPU allocation events. Pool reuse and frees affect actual memory usage. The final two columns refer to correlation coverage and the sum of unassigned kernel durations in the lighter trace. The other columns come from the heavier run.

</details>

## Further evidence

[Phase and rank totals](tables/phase.csv) · [Duration deltas](tables/timing-delta.csv) · [Rank skew](tables/skew.csv) · [Schedule, RPC and kernels by pass](tables/passes.csv) · [Kernel breakdown](tables/kernels.csv) · [Shape and stack counts](tables/full-detail.csv) · [Profiler metadata](tables/full.csv) · [Timing anchors](tables/timeline.csv) · [First decode by rank](tables/boundary.csv) · [Transition deltas](tables/transition-delta.csv).

The 1,024/512 row is an unprofiled workload. This study has no matching 1,024/512 CPU/GPU timeline. The two paired shapes cannot establish a cause for that result or for dynamic batching tails. AI assistance was used to collect, analyze and present the measurements.
