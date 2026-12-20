# #293 · JIT warmup and capacity-based prefill

**C** #257 · **E0** #293 warmup · **E** #293 with Auto

Two H100 SXM GPUs, Inkling-2 Mini VarLoop, TP2, three Core passes, 3,072 KV blocks. [Measurements and scope](METHODS.md) · [Measurement protocol](REPRODUCE.md) · [Source trace index](tables/sources.csv).

On H100 SXM TP2, the 128-token prompt reached **30.06 ms TTFT P50 on #257**, **29.58 ms with the new warmup alone** and **23.43 ms after adding FULL capacities**. The extra capacities produced most of the observed reduction. They also cost 62 MiB per GPU and raised variable C8 ITL P95 from 17.85 to 25.71 ms relative to warmup alone. Leave the capacity list empty when streaming smoothness or memory is the priority.

## Unprofiled serving

![Current H100 TP2 comparisons](charts/PR-293-performance.png)

| Workload | C tok/s | E0 tok/s | E tok/s | E0 vs C | E vs E0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · 128/128 | 138.29 | 138.77 | 139.59 | +0.3% | +0.6% |
| C1 · 4096/128 | 115.97 | 117.49 | 116.93 | +1.3% | −0.5% |
| C1 · 1024/512 | 139.46 | 140.51 | 140.01 | +0.8% | −0.4% |
| Variable C8 | 633.28 | 626.35 | 622.26 | −1.1% | −0.7% |
| Mixed C8 | 254.13 | 256.27 | 252.30 | +0.8% | −1.5% |
| Dynamic C128 | 3,226.87 | 3,128.21 | 3,094.18 | −3.1% | −1.1% |

Latency entries show P50 / P95 in milliseconds. Each entry is the median of the three corresponding window values after warmup. A change is relative to the arm named in its column. All services handled the same input IDs. All completed requests count toward throughput. ITL excludes streams with multiple token IDs in any one event.

| Workload | Arm | Output tok/s | TTFT | TPOT | ITL | E2E | ITL coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · 128/128 | C | 138.29 | 30.06 / 31.23 | 7.05 / 7.21 | 7.02 / 8.14 | 926.25 / 946.06 | 24 / 24 |
| C1 · 128/128 | E0 | 138.77 | 29.58 / 30.77 | 7.07 / 7.24 | 7.05 / 8.15 | 926.82 / 950.68 | 24 / 24 |
| C1 · 128/128 | E | 139.59 | 23.43 / 24.54 | 7.05 / 7.19 | 7.03 / 8.08 | 919.16 / 937.19 | 24 / 24 |
| C1 · 4096/128 | C | 115.97 | 204.53 / 207.97 | 7.07 / 7.12 | 7.02 / 8.12 | 1,101.51 / 1,110.46 | 12 / 12 |
| C1 · 4096/128 | E0 | 117.49 | 203.86 / 206.28 | 7.05 / 7.22 | 7.03 / 8.24 | 1,102.62 / 1,123.29 | 12 / 12 |
| C1 · 4096/128 | E | 116.93 | 202.65 / 205.81 | 7.06 / 7.13 | 7.02 / 8.08 | 1,097.41 / 1,110.12 | 12 / 12 |
| C1 · 1024/512 | C | 139.46 | 58.37 / 58.64 | 7.08 / 7.08 | 7.05 / 8.14 | 3,675.52 / 3,676.67 | 9 / 9 |
| C1 · 1024/512 | E0 | 140.51 | 57.71 / 58.34 | 7.09 / 7.12 | 7.01 / 8.12 | 3,680.26 / 3,694.91 | 9 / 9 |
| C1 · 1024/512 | E | 140.01 | 56.50 / 57.17 | 7.04 / 7.10 | 6.99 / 8.08 | 3,655.83 / 3,686.61 | 8 / 9 |
| Variable C8 | C | 633.28 | 62.62 / 80.54 | 9.10 / 10.76 | 7.66 / 18.96 | 197.86 / 210.94 | 96 / 96 |
| Variable C8 | E0 | 626.35 | 59.92 / 78.00 | 9.27 / 10.78 | 7.72 / 17.85 | 199.13 / 207.70 | 96 / 96 |
| Variable C8 | E | 622.26 | 58.07 / 83.79 | 9.39 / 10.94 | 7.71 / 25.71 | 202.05 / 219.62 | 96 / 96 |
| Mixed C8 | C | 254.13 | 367.97 / 456.54 | 11.68 / 31.67 | 7.54 / 32.84 | 667.73 / 1,206.36 | 24 / 24 |
| Mixed C8 | E0 | 256.27 | 166.55 / 395.84 | 14.14 / 31.41 | 7.58 / 29.62 | 623.80 / 1,205.27 | 24 / 24 |
| Mixed C8 | E | 252.30 | 211.50 / 438.83 | 13.75 / 24.53 | 7.70 / 42.38 | 654.85 / 1,211.89 | 24 / 24 |
| Dynamic C128 | C | 3,226.87 | 230.08 / 354.48 | 19.62 / 30.20 | 13.01 / 63.55 | 624.86 / 725.71 | 384 / 384 |
| Dynamic C128 | E0 | 3,128.21 | 246.55 / 385.82 | 19.87 / 32.09 | 10.44 / 67.40 | 617.98 / 761.10 | 384 / 384 |
| Dynamic C128 | E | 3,094.18 | 244.19 / 368.73 | 19.19 / 30.07 | 11.82 / 65.49 | 634.42 / 747.07 | 384 / 384 |

All 165 paired generations outside Dynamic C128 matched per comparison. Differences in Dynamic C128 were C vs E0 37/384, E0 vs E 33/384, C vs E 31/384. Those are sequence comparisons on fixed prompts. The first differing token alone cannot establish the cause. [Generated sequence pairs](tables/sequences.csv) · [First mismatches](tables/divergences.csv) · [Individual windows including warmups](tables/windows.csv) · [All paired metrics](tables/pairs.csv).

## Startup and actual execution

| Arm | Commit | Ready s | Graphs / rank | Blocks | KV tokens | MiB R0 / R1 | Keys | JIT s R0 / R1 | Warnings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 15e8560 | 70.19 | 160 | 3072 | 13919 | 16291 / 16291 | not reported | 0.0 / 0.0 | 4 |
| E0 | a3aff04 | 72.25 | 160 | 3072 | 13919 | 16291 / 16291 | 73 | 2.19 / 2.27 | 0 |
| E | a3aff04 | 71.21 | 185 | 3072 | 13919 | 16353 / 16353 | 73 | 0.6 / 0.57 | 0 |

The reported memory is the post-run device reading. It includes the process and CUDA runtime. The native JIT registry was enabled in all arms. A missing key count means no matching log record. The two ranks warm up concurrently. B ran first on the shared machine. The [timestamp audit](tables/jit-warnings.csv) separates warning times from measured windows to the resolution of the service log.

| Workload | Arm | Forwards | FULL | PW | Padded FULL | Padded PW | Eager / miss | Core reuse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 / 128 | C | 640 | 635 | 5 | 0 | 0 | 0 | 0 |
| 128 / 128 | E0 | 640 | 635 | 5 | 0 | 0 | 0 | 0 |
| 128 / 128 | E | 640 | 640 | 0 | 0 | 0 | 0 | 0 |
| 4096 / 128 | C | 675 | 635 | 40 | 0 | 0 | 0 | 0 |
| 4096 / 128 | E0 | 675 | 635 | 40 | 0 | 0 | 0 | 0 |
| 4096 / 128 | E | 675 | 640 | 35 | 0 | 0 | 0 | 0 |
| Variable C8 | C | 368 | 308 | 60 | 16 | 40 | 0 | 0 |
| Variable C8 | E0 | 366 | 304 | 62 | 32 | 57 | 0 | 0 |
| Variable C8 | E | 393 | 333 | 60 | 80 | 45 | 0 | 0 |
| Mixed C8 | C | 724 | 638 | 86 | 185 | 13 | 0 | 0 |
| Mixed C8 | E0 | 721 | 635 | 86 | 175 | 13 | 0 | 0 |
| Mixed C8 | E | 725 | 646 | 79 | 185 | 13 | 0 | 0 |

PW denotes PIECEWISE. The padded columns are subsets of their respective successful replay counts. Each line counts logical forwards once after matching both ranks. Dynamic C8 diagnostics used the same input waves but ran separately from the timing windows. The batch sequences can change. See [live and physical widths](tables/widths.csv), [rank agreement and routes](tables/paths.csv), [RPC senders](tables/rpc.csv), [host call times](tables/rpc-timing.csv), [per-pass reply metadata](tables/rpc-steps.csv) and [tensor types](tables/types.csv).

![Change in actual execution](charts/PR-293-focus.png)

## Reading the traces

The lighter trace supplies timing. The second pass records shapes, Python stacks and memory events. They are different executions. The timeline aligns each service to client send, and the zoom aligns both services to the scheduler consuming the last sampling reply of prefill. Each pair uses one scale across both panels. The Coda-to-Core marker includes useful Prelude work and host delays. Triggering these views adds overhead, so all performance comparisons above use unprofiled service windows.

Times in the phase tables are in milliseconds. Submit covers the engine’s execute call. The separate RPC table times both dispatch calls where present. It also reports elapsed time from the last RPC return until the scheduler consumes that result, which includes execution and queue residence. Worker is the total annotated host range. Graph API and kernel counts show rank 0 / rank 1. Other rank-specific times are arithmetic means of the two measurements, including kernel union, cumulative copy time and host synchronization. Uncovered time is the portion of the phase's attributed GPU span with no correlated worker activity. Other work may execute there. Sync, worker and GPU time can overlap.

The handoff tables give host times in ms from client send. The receipt and commit are for the final prefill sample. The GPU column is the interval in ms from the last mapped Coda kernel ending to the first Core 0 kernel starting, per rank. The last two columns report P95 absolute rank skew in µs for Decode worker entry and the first graph launch of a pass. A row with simultaneous activity on both devices does not by itself establish load balance.

## C1 · 128/128

All five prefill passes used PIECEWISE on C and E0. With the capacity list, 5 used FULL and 0 used PIECEWISE. Rank 0 prefill graph launches went 53 → 53 → 5. The sum of annotated rank 0 worker time in prefill went 28.08 → 29.34 → 10.67 ms. All three runs retained the same 635 decode replays. This puts the biggest observed TTFT reduction on the fresh-prompt execution path.

| Arm | Dispatch | Total RPCs | Reused Core | Prefill FULL | Prefill PW | Decode FULL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C | `execute_model` × 640 + `sample_tokens` × 640 | 1280 | 0 | 0 | 5 | 635 |
| E0 | `execute_model` × 640 + `sample_tokens` × 640 | 1280 | 0 | 0 | 5 | 635 |
| E | `execute_model` × 640 + `sample_tokens` × 640 | 1280 | 0 | 5 | 0 | 635 |

| Arm | Phase | Passes | Submit | Worker | Graph API | Kernels | Kernel ms | Copies | Sync | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Prefill | 5 | 0.628 | 26.488 | 53 / 53 | 1004 / 1004 | 16.399 | 0.018 | 0.050 | 10.039 |
| C | Decode | 635 | 35.454 | 785.119 | 635 / 635 | 120793 / 120793 | 873.810 | 1.850 | 5.181 | 328.220 |
| E0 | Prefill | 5 | 0.462 | 27.290 | 53 / 53 | 1004 / 1004 | 17.192 | 0.018 | 0.054 | 10.531 |
| E0 | Decode | 635 | 31.580 | 790.050 | 635 / 635 | 120793 / 120793 | 887.146 | 1.848 | 5.654 | 337.019 |
| E | Prefill | 5 | 0.795 | 9.641 | 5 / 5 | 1052 / 1052 | 11.467 | 0.018 | 1.860 | 2.583 |
| E | Decode | 635 | 31.407 | 781.525 | 635 / 635 | 120793 / 120793 | 873.846 | 1.843 | 5.353 | 333.668 |

| Change | Phase | Δ submit | Δ worker | Δ kernels | Δ uncovered | Δ span | Δ sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C → E0 | Prefill | -0.166 | +0.802 | +0.793 | +0.492 | +1.285 | +0.004 |
| C → E0 | Decode | -3.875 | +4.931 | +13.336 | +8.799 | +22.132 | +0.473 |
| E0 → E | Prefill | +0.333 | -17.649 | -5.725 | -7.948 | -13.673 | +1.805 |
| E0 → E | Decode | -0.173 | -8.524 | -13.300 | -3.351 | -16.656 | -0.301 |
| C → E | Prefill | +0.167 | -16.847 | -4.932 | -7.456 | -12.388 | +1.809 |
| C → E | Decode | -4.047 | -3.594 | +0.035 | +5.448 | +5.476 | +0.171 |

| Arm | Receipt | Commit end | Prelude MP | Core 0 MP | Receipt to Prelude µs | GPU Coda → Core 0 | Worker skew µs | Graph skew µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 45.142 | 45.184 | 46.515 | 46.808 | 1,373.3 | 12.810 / 12.103 | 1,921.0 | 2,493.0 |
| E0 | 46.893 | 46.932 | 48.217 | 48.427 | 1,324.1 | 12.723 / 11.975 | 2,003.4 | 2,667.9 |
| E | 30.568 | 30.606 | 31.906 | 32.165 | 1,337.6 | 10.511 / 10.050 | 1,973.9 | 2,632.2 |

[Ops excerpt for all six services](tables/W1-ops-all.json.gz) · [Stacks and memory run excerpt](tables/W1-full-all.json.gz) · [Original recording IDs](tables/sources.csv). Each excerpt keeps the handoff slice. Open the gzip file in a local Perfetto viewer.

#### #257 → #293 warmup

![Full request for #257 → #293 warmup, C1 · 128/128](charts/293/C-E0-W1-request.png)

![First decode for #257 → #293 warmup, C1 · 128/128](charts/293/C-E0-W1-handoff.png)

#### #293 warmup → #293 with Auto

![Full request for #293 warmup → #293 with Auto, C1 · 128/128](charts/293/E0-E-W1-request.png)

![First decode for #293 warmup → #293 with Auto, C1 · 128/128](charts/293/E0-E-W1-handoff.png)

#### #257 → #293 with Auto

![Full request for #257 → #293 with Auto, C1 · 128/128](charts/293/C-E-W1-request.png)

![First decode for #257 → #293 with Auto, C1 · 128/128](charts/293/C-E-W1-handoff.png)

<details>
<summary>Trace checks and allocation activity</summary>

| Arm | Rank | Shapes | Python frames | Memory events | GPU alloc | GPU free | Allocated MiB | Ops linked | Unlinked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0 | 64529 | 1209465 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 27.47 |
| C | 1 | 64529 | 3348774 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 28.47 |
| E0 | 0 | 64529 | 1241327 | 8448 | 3264 | 2880 | 617.02 | 121797 / 123461 | 28.03 |
| E0 | 1 | 64529 | 3199363 | 8832 | 3264 | 3264 | 617.02 | 121797 / 123461 | 30.83 |
| E | 0 | 61418 | 1190973 | 8044 | 3072 | 2688 | 169.74 | 121845 / 123509 | 27.42 |
| E | 1 | 61418 | 3346821 | 8428 | 3072 | 3072 | 169.74 | 121845 / 123509 | 28.22 |

Allocated MiB sums positive GPU allocation events. Pool reuse and frees affect actual memory usage. The final two columns refer to correlation coverage and the sum of unassigned kernel durations in the lighter trace. The other columns come from the heavier run.

</details>

## C1 · 4096/128

The long prompt produced eight chunks and 40 prefill passes. The extra capacities enabled FULL on 5 passes and left 35 PIECEWISE passes. Rank 0 recorded 424 → 424 → 376 prefill graph launches. The benefit is smaller on this workload. The unprofiled first-token median changed from 204.53 to 203.86 to 202.65 ms. Later chunks still need the regular route.

| Arm | Dispatch | Total RPCs | Reused Core | Prefill FULL | Prefill PW | Decode FULL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C | `execute_model` × 675 + `sample_tokens` × 675 | 1350 | 0 | 0 | 40 | 635 |
| E0 | `execute_model` × 675 + `sample_tokens` × 675 | 1350 | 0 | 0 | 40 | 635 |
| E | `execute_model` × 675 + `sample_tokens` × 675 | 1350 | 0 | 5 | 35 | 635 |

| Arm | Phase | Passes | Submit | Worker | Graph API | Kernels | Kernel ms | Copies | Sync | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Prefill | 40 | 2.781 | 188.426 | 424 / 424 | 9240 / 9240 | 195.651 | 0.317 | 5.554 | 20.829 |
| C | Decode | 635 | 32.713 | 772.603 | 635 / 635 | 120793 / 120793 | 863.759 | 1.840 | 5.144 | 309.299 |
| E0 | Prefill | 40 | 2.920 | 192.010 | 424 / 424 | 9240 / 9240 | 197.800 | 0.319 | 6.663 | 22.691 |
| E0 | Decode | 635 | 30.111 | 795.685 | 635 / 635 | 120793 / 120793 | 884.415 | 1.840 | 4.983 | 326.899 |
| E | Prefill | 40 | 2.533 | 168.285 | 376 / 376 | 9288 / 9288 | 190.339 | 0.322 | 14.812 | 13.247 |
| E | Decode | 635 | 28.910 | 784.906 | 635 / 635 | 120793 / 120793 | 885.285 | 1.835 | 4.939 | 320.265 |

| Change | Phase | Δ submit | Δ worker | Δ kernels | Δ uncovered | Δ span | Δ sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C → E0 | Prefill | +0.138 | +3.584 | +2.149 | +1.862 | +4.011 | +1.109 |
| C → E0 | Decode | -2.602 | +23.082 | +20.656 | +17.600 | +38.268 | -0.161 |
| E0 → E | Prefill | -0.387 | -23.725 | -7.461 | -9.444 | -16.902 | +8.149 |
| E0 → E | Decode | -1.201 | -10.779 | +0.870 | -6.634 | -5.782 | -0.044 |
| C → E | Prefill | -0.249 | -20.141 | -5.312 | -7.582 | -12.891 | +9.258 |
| C → E | Decode | -3.803 | +12.303 | +21.526 | +10.966 | +32.486 | -0.205 |

| Arm | Receipt | Commit end | Prelude MP | Core 0 MP | Receipt to Prelude µs | GPU Coda → Core 0 | Worker skew µs | Graph skew µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 231.743 | 231.764 | 233.217 | 233.398 | 1,473.7 | 5.528 / 4.652 | 1,845.5 | 2,203.7 |
| E0 | 235.928 | 235.957 | 237.400 | 237.558 | 1,472.3 | 5.449 / 4.809 | 1,972.1 | 2,532.6 |
| E | 218.997 | 219.020 | 220.458 | 220.637 | 1,460.9 | 5.392 / 4.628 | 1,931.2 | 2,555.8 |

[Ops excerpt for all six services](tables/W3-ops-all.json.gz) · [Stacks and memory run excerpt](tables/W3-full-all.json.gz) · [Original recording IDs](tables/sources.csv). Each excerpt keeps the handoff slice. Open the gzip file in a local Perfetto viewer.

#### #257 → #293 warmup

![Full request for #257 → #293 warmup, C1 · 4096/128](charts/293/C-E0-W3-request.png)

![First decode for #257 → #293 warmup, C1 · 4096/128](charts/293/C-E0-W3-handoff.png)

#### #293 warmup → #293 with Auto

![Full request for #293 warmup → #293 with Auto, C1 · 4096/128](charts/293/E0-E-W3-request.png)

![First decode for #293 warmup → #293 with Auto, C1 · 4096/128](charts/293/E0-E-W3-handoff.png)

#### #257 → #293 with Auto

![Full request for #257 → #293 with Auto, C1 · 4096/128](charts/293/C-E-W3-request.png)

![First decode for #257 → #293 with Auto, C1 · 4096/128](charts/293/C-E-W3-handoff.png)

<details>
<summary>Trace checks and allocation activity</summary>

| Arm | Rank | Shapes | Python frames | Memory events | GPU alloc | GPU free | Allocated MiB | Ops linked | Unlinked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0 | 90946 | 1458692 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 29.07 |
| C | 1 | 90946 | 3443752 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 28.94 |
| E0 | 0 | 90946 | 1501414 | 11927 | 4818 | 4413 | 9,753.33 | 130033 / 131788 | 29.55 |
| E0 | 1 | 90946 | 3750205 | 12332 | 4818 | 4818 | 9,753.33 | 130033 / 131788 | 29.86 |
| E | 0 | 87843 | 1430183 | 11517 | 4626 | 4221 | 8,607.70 | 130081 / 131836 | 29.03 |
| E | 1 | 87843 | 3933697 | 11922 | 4626 | 4626 | 8,607.70 | 130081 / 131836 | 29.10 |

Allocated MiB sums positive GPU allocation events. Pool reuse and frees affect actual memory usage. The final two columns refer to correlation coverage and the sum of unassigned kernel durations in the lighter trace. The other columns come from the heavier run.

</details>

## Further evidence

[Phase and rank totals](tables/phase.csv) · [Duration deltas](tables/timing-delta.csv) · [Rank skew](tables/skew.csv) · [Schedule, RPC and kernels by pass](tables/passes.csv) · [Kernel breakdown](tables/kernels.csv) · [Shape and stack counts](tables/full-detail.csv) · [Profiler metadata](tables/full.csv) · [Timing anchors](tables/timeline.csv) · [First decode by rank](tables/boundary.csv) · [Transition deltas](tables/transition-delta.csv).

The 1,024/512 row is an unprofiled workload. This study has no matching 1,024/512 CPU/GPU timeline. The two paired shapes cannot establish a cause for that result or for dynamic batching tails. AI assistance was used to collect, analyze and present the measurements.
