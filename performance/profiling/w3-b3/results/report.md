# W3 single-request profiling on 910B3

A ran upstream 4821d47 with caching off. D ran the final PR 145e71f with a primed prefix and paged FIA. Profiler durations describe diagnostic windows. The unprofiled Phase 2 A/D target throughput changed by +10.31% and +9.03% in the two B3 W3 pairs. [Frozen unprofiled results](https://github.com/NEMOyota/vllm-rlt/blob/6e436fcc49a6be6ef7509dfef9e1a9214b1ea4e1/performance/rounds-all.csv).

## Whole-request Ops-only

Submission through token 128 and synchronized drain.

Both arms ran on physical 910B3 card 2 with CPU set 48-71. The two profiler modes ran on separate cards with a shared host. Timing comparisons are within each mode.

[Overview timeline](ops-only-request-overview.svg)
[Prefill timeline](ops-only-request-prefill.svg)
[Decode timeline](ops-only-request-decode.svg)

| Measured quantity | A | D | D minus A |
| --- | ---: | ---: | ---: |
| hits (complete target) | 0.00 | 3,072.00 | +3,072.00 |
| rows (complete target) | 4,096.00 | 1,024.00 | -3,072.00 |
| fia (complete target) | 0.00 | 384.00 | +384.00 |
| sdpa (complete target) | 13,728.00 | 12,192.00 | -1,536.00 |
| Target allocator high-water mark (MiB) | 9,217.07 | 9,216.47 | -0.60 |
| through-first-token, wall_ms | 5,524.40 | 1,093.56 | -4,430.84 |
| through-first-token, visible_device_union_ms | 2,778.04 | 635.02 | -2,143.02 |
| through-first-token, no_visible_device_ms | 2,746.36 | 458.54 | -2,287.82 |
| after-first-token, wall_ms | 43,238.74 | 44,203.64 | +964.91 |
| after-first-token, visible_device_union_ms | 16,957.57 | 16,955.11 | -2.46 |
| after-first-token, no_visible_device_ms | 26,281.16 | 27,248.53 | +967.37 |
| drain, wall_ms | 0.20 | 0.21 | +0.01 |
| drain, visible_device_union_ms | 0.00 | 0.00 | +0.00 |
| drain, no_visible_device_ms | 0.20 | 0.21 | +0.01 |
| coda host submit span (ms) | 209.72 | 209.43 | -0.29 |
| prefill host submit span (ms) | 5,518.10 | 1,085.91 | -4,432.19 |
| prelude host submit span (ms) | 191.68 | 192.39 | +0.71 |
| recurrent host submit span (ms) | 42,587.92 | 43,552.89 | +964.98 |

[Operator counts and inclusive time differences](ops-only-request-operator-deltas.csv). Device union counts overlapping streams once. Host and CANN durations may overlap each other and device work. Synchronization and copy families follow exported operator names. Blank byte counts mean unavailable. Memory peaks include resident allocations and profiling effects.

## Local Full window

Both Full captures start at input position 3840 and stop after token 2 and synchronization. Tokens 3–128 ran outside the profiler. The first delivery span below starts at the last prefill chunk.

Both arms ran on physical 910B3 card 3 with CPU set 72-95. The two profiler modes ran on separate cards with a shared host. Timing comparisons are within each mode.

[Overview timeline](full-short-overview.svg)
[Prefill timeline](full-short-prefill.svg)
[Decode timeline](full-short-decode.svg)

| Measured quantity | A | D | D minus A |
| --- | ---: | ---: | ---: |
| hits (complete target) | 0.00 | 3,072.00 | +3,072.00 |
| rows (complete target) | 4,096.00 | 1,024.00 | -3,072.00 |
| fia (complete target) | 0.00 | 384.00 | +384.00 |
| sdpa (complete target) | 13,728.00 | 12,192.00 | -1,536.00 |
| Target allocator high-water mark (MiB) | 9,217.07 | 9,216.47 | -0.60 |
| through-first-token, wall_ms | 2,928.92 | 2,150.74 | -778.18 |
| through-first-token, visible_device_union_ms | 183.54 | 161.13 | -22.41 |
| through-first-token, no_visible_device_ms | 2,745.38 | 1,989.62 | -755.77 |
| after-first-token, wall_ms | 2,636.92 | 2,590.78 | -46.14 |
| after-first-token, visible_device_union_ms | 133.31 | 133.28 | -0.02 |
| after-first-token, no_visible_device_ms | 2,503.61 | 2,457.49 | -46.12 |
| drain, wall_ms | 0.36 | 0.34 | -0.02 |
| drain, visible_device_union_ms | 0.00 | 0.00 | +0.00 |
| drain, no_visible_device_ms | 0.36 | 0.34 | -0.02 |
| coda host submit span (ms) | 10.52 | 9.48 | -1.04 |
| prefill host submit span (ms) | 2,921.74 | 2,143.09 | -778.65 |
| prelude host submit span (ms) | 4.12 | 3.91 | -0.20 |
| recurrent host submit span (ms) | 2,622.56 | 2,576.87 | -45.69 |

[Operator counts and inclusive time differences](full-short-operator-deltas.csv). Device union counts overlapping streams once. Host and CANN durations may overlap each other and device work. Synchronization and copy families follow exported operator names. Blank byte counts mean unavailable. Memory peaks include resident allocations and profiling effects.

## Source attribution

D reuses 3,072 input tokens and schedules four chunks. A schedules sixteen. On eligible chunks D supplies pool views, per-layer page IDs and query/KV lengths to FIA. The remaining 127 output intervals run the regular decode path. The combined A/D comparison changes both prefill rows and attention routing. [Final FIA dispatch](https://github.com/NEMOyota/vllm-rlt/blob/145e71fdae0d156712cbac1233d0b6feceec83fa/vllm_rlt/kernels/ascend_attention.py#L353-L420) · [Upstream Ascend path](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/kernels/ascend_attention.py)

## Coverage

Both Ops-only whole-request captures and both local Full captures exported with the planned evidence.

Full coverage is limited to the final 256-token prefill chunk and the first decode iteration. The complete-request CPU/CANN/NPU timeline comes from Ops-only.

The trace index identifies the original exports by relative path, size and SHA-256. The public URI is filled after the owner releases a trace.
