# PR #292 · Measured blocks

The four columns follow launch order. Intervals are the observed minima and maxima across two services per revision. Paired changes are B relative to A. Positive latency changes are slower. All latency values are HTTP milliseconds. Rows flagged for JIT below are raw observations only. A pair with a flagged block does not count as a warmed comparison.

## C1 128/128

| Metric | A1 | B1 | B2 | A2 | A range | B range | B1/A1 | B2/A2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 138.49 | 183.19 | 174.06 | 138.92 | 138.49 to 138.92 | 174.06 to 183.19 | +32.28% | +25.29% |
| TTFT p50 | 31.54 | 26.75 | 27.71 | 29.08 | 29.08 to 31.54 | 26.75 to 27.71 | -15.18% | -4.72% |
| TTFT p95 | 32.05 | 27.98 | 28.61 | 29.85 | 29.85 to 32.05 | 27.98 to 28.61 | -12.70% | -4.17% |
| TPOT p50 | 7.02 | 5.29 | 5.58 | 7.00 | 7.00 to 7.02 | 5.29 to 5.58 | -24.73% | -20.24% |
| TPOT p95 | 7.24 | 5.32 | 5.66 | 7.15 | 7.15 to 7.24 | 5.32 to 5.66 | -26.44% | -20.92% |
| ITL p95 | 8.17 | 6.49 | 6.54 | 8.08 | 8.08 to 8.17 | 6.49 to 6.54 | -20.60% | -19.11% |
| E2E p50 | 923.34 | 698.89 | 735.93 | 917.99 | 917.99 to 923.34 | 698.89 to 735.93 | -24.31% | -19.83% |
| E2E p95 | 951.56 | 703.07 | 746.13 | 938.25 | 938.25 to 951.56 | 703.07 to 746.13 | -26.11% | -20.48% |
| First ITL p95 | 9.57 | 9.30 | 8.52 | 9.53 | 9.53 to 9.57 | 8.52 to 9.30 | -2.79% | -10.62% |

| Block | Complete | Tokens | Grouped ID streams | ITL intervals | Peak blocks | JIT warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 8/8 | 1024 | 0 | 1016 | 108 | 0 |
| B1 | 8/8 | 1024 | 0 | 1016 | 108 | 0 |
| B2 | 8/8 | 1024 | 0 | 1016 | 108 | 0 |
| A2 | 8/8 | 1024 | 0 | 1016 | 108 | 0 |

## Mixed C8

| Metric | A1 | B1 | B2 | A2 | A range | B range | B1/A1 | B2/A2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 262.59 | 288.84 | 290.01 | 267.34 | 262.59 to 267.34 | 288.84 to 290.01 | +10.00% | +8.48% |
| TTFT p50 | 377.07 | 195.84 | 170.47 | 328.71 | 328.71 to 377.07 | 170.47 to 195.84 | -48.06% | -48.14% |
| TTFT p95 | 419.74 | 395.00 | 335.22 | 423.82 | 419.74 to 423.82 | 335.22 to 395.00 | -5.89% | -20.90% |
| TPOT p50 | 9.36 | 14.98 | 14.71 | 10.97 | 9.36 to 10.97 | 14.71 to 14.98 | +59.92% | +34.06% |
| TPOT p95 | 24.04 | 26.96 | 28.04 | 35.23 | 24.04 to 35.23 | 26.96 to 28.04 | +12.12% | -20.39% |
| ITL p95 | 28.71 | 31.46 | 26.30 | 29.14 | 28.71 to 29.14 | 26.30 to 31.46 | +9.57% | -9.77% |
| E2E p50 | 628.38 | 618.51 | 575.89 | 651.81 | 628.38 to 651.81 | 575.89 to 618.51 | -1.57% | -11.65% |
| E2E p95 | 1182.42 | 1087.84 | 1065.71 | 1168.26 | 1168.26 to 1182.42 | 1065.71 to 1087.84 | -8.00% | -8.78% |
| First ITL p95 | 78.96 | 62.59 | 65.86 | 52.34 | 52.34 to 78.96 | 62.59 to 65.86 | -20.73% | +25.83% |

| Block | Complete | Tokens | Grouped ID streams | ITL intervals | Peak blocks | JIT warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 8/8 | 352 | 0 | 344 | 2065 | 0 |
| B1 | 8/8 | 352 | 0 | 344 | 1698 | 0 |
| B2 | 8/8 | 352 | 0 | 344 | 1644 | 0 |
| A2 | 8/8 | 352 | 0 | 344 | 2115 | 0 |

## Variable C8

| Metric | A1 | B1 | B2 | A2 | A range | B range | B1/A1 | B2/A2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 627.23 | 603.70 | 657.38 | 652.45 | 627.23 to 652.45 | 603.70 to 657.38 | -3.75% | +0.76% |
| TTFT p50 | 62.98 | 66.98 | 64.23 | 57.54 | 57.54 to 62.98 | 64.23 to 66.98 | +6.36% | +11.63% |
| TTFT p95 | 86.48 | 96.42 | 83.86 | 84.50 | 84.50 to 86.48 | 83.86 to 96.42 | +11.50% | -0.76% |
| TPOT p50 | 9.11 | 9.23 | 8.73 | 8.84 | 8.84 to 9.11 | 8.73 to 9.23 | +1.31% | -1.23% |
| TPOT p95 | 10.79 | 11.13 | 10.22 | 10.78 | 10.78 to 10.79 | 10.22 to 11.13 | +3.12% | -5.18% |
| ITL p95 | 15.37 | 26.68 | 13.09 | 15.21 | 15.21 to 15.37 | 13.09 to 26.68 | +73.61% | -13.95% |
| E2E p50 | 200.89 | 207.77 | 191.85 | 197.47 | 197.47 to 200.89 | 191.85 to 207.77 | +3.43% | -2.85% |
| E2E p95 | 212.92 | 222.54 | 201.41 | 209.60 | 209.60 to 212.92 | 201.41 to 222.54 | +4.52% | -3.91% |
| First ITL p95 | 49.76 | 56.75 | 47.96 | 50.40 | 49.76 to 50.40 | 47.96 to 56.75 | +14.05% | -4.84% |

| Block | Complete | Tokens | Grouped ID streams | ITL intervals | Peak blocks | JIT warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 32/32 | 512 | 0 | 480 | 678 | 0 |
| B1 | 32/32 | 512 | 0 | 480 | 732 | 0 |
| B2 | 32/32 | 512 | 0 | 480 | 732 | 0 |
| A2 | 32/32 | 512 | 0 | 480 | 762 | 0 |

## Dynamic C128

| Metric | A1 | B1 | B2 | A2 | A range | B range | B1/A1 | B2/A2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 3374.03 | 3346.07 | 2950.24 | 3478.72 | 3374.03 to 3478.72 | 2950.24 to 3346.07 | -0.83% | -15.19% |
| TTFT p50 | 277.11 | 260.11 | 223.15 | 190.23 | 190.23 to 277.11 | 223.15 to 260.11 | -6.14% | +17.30% |
| TTFT p95 | 316.53 | 311.16 | 426.31 | 314.66 | 314.66 to 316.53 | 311.16 to 426.31 | -1.70% | +35.48% |
| TPOT p50 | 18.09 | 18.80 | 24.46 | 18.48 | 18.09 to 18.48 | 18.80 to 24.46 | +3.95% | +32.37% |
| TPOT p95 | 28.92 | 31.72 | 41.32 | 30.71 | 28.92 to 30.71 | 31.72 to 41.32 | +9.66% | +34.53% |
| ITL p95 | 57.69 | 64.49 | 123.47 | 49.83 | 49.83 to 57.69 | 64.49 to 123.47 | +11.79% | +147.80% |
| E2E p50 | 608.65 | 591.08 | 707.15 | 562.33 | 562.33 to 608.65 | 591.08 to 707.15 | -2.89% | +25.75% |
| E2E p95 | 714.55 | 724.30 | 818.33 | 687.22 | 687.22 to 714.55 | 724.30 to 818.33 | +1.37% | +19.08% |
| First ITL p95 | 116.48 | 118.57 | 163.32 | 122.31 | 116.48 to 122.31 | 118.57 to 163.32 | +1.80% | +33.53% |

| Block | Complete | Tokens | Grouped ID streams | ITL intervals | Peak blocks | JIT warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 128/128 | 2545 | 1 | 2397 | 2910 | 0 |
| B1 | 128/128 | 2545 | 0 | 2417 | 2892 | 0 |
| B2 | 128/128 | 2545 | 2 | 2373 | 2796 | 4 |
| A2 | 128/128 | 2545 | 0 | 2417 | 2796 | 2 |

## Output IDs

| Workload | A1/B1 | A2/B2 | A1/A2 | B1/B2 | Stable first forks | Stable whole outputs differing across builds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 128/128 | 0/8 | 0/8 | 0/8 | 0/8 | 0 | 0 |
| Mixed C8 | 0/8 | 0/8 | 0/8 | 0/8 | 0 | 0 |
| Variable C8 | 0/32 | 0/32 | 0/32 | 0/32 | 0 | 0 |
| Dynamic C128 | 7/128 | 8/128 | 8/128 | 8/128 | 0 | 0 |

Each cell counts different output sequences over completed pairs. A stable first fork means the two runs of each build agree at the first differing position, with identical earlier IDs. It need not persist through the entire sequence.

## Service resources

| Block | Rank | Start s | Graphs | Observed peak KV | Allocated GiB | Reserved GiB | Active / waiting / KV after drain | Worker rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 0 | 76.34 | 160 | 2910 | 12.56 | 13.01 | 0.0/0.0/0 | 0 |
| A1 | 1 | 76.34 | 160 | 2910 | 12.56 | 13.01 | 0.0/0.0/0 | 0 |
| B1 | 0 | 70.28 | 160 | 2892 | 12.55 | 13.02 | 0.0/0.0/0 | 0 |
| B1 | 1 | 70.28 | 160 | 2892 | 12.55 | 13.02 | 0.0/0.0/0 | 0 |
| B2 | 0 | 72.34 | 160 | 2796 | 12.56 | 13.02 | 0.0/0.0/0 | 0 |
| B2 | 1 | 72.34 | 160 | 2796 | 12.56 | 13.02 | 0.0/0.0/0 | 0 |
| A2 | 0 | 71.27 | 160 | 2796 | 12.56 | 13.01 | 0.0/0.0/0 | 0 |
| A2 | 1 | 71.27 | 160 | 2796 | 12.56 | 13.01 | 0.0/0.0/0 | 0 |

## Separate profiles

| Phase | Metric | A | B | B minus A |
| --- | --- | ---: | ---: | ---: |
| Prefill | wall_ms | 36.99 | 34.36 | -2.63 |
| Prefill | kernel_busy_ms | 21.68 | 18.19 | -3.49 |
| Prefill | idle_gap_ms | 15.27 | 16.13 | 0.85 |
| Prefill | inner_gaps_ms | 5.45 | 6.45 | 1.00 |
| Prefill | max_gap_ms | 6.43 | 6.49 | 0.07 |
| Prefill | kernels | 2036 | 2036 | 0 |
| Prefill | cudaGraphLaunch | 106 | 106 | 0 |
| Prefill | cudaLaunchKernel | 354 | 354 | 0 |
| Prefill | host_rpc | 10 | 5 | -5 |
| Prefill | host_rpc_ms | 0.47 | 0.51 | 0.03 |
| Prefill | sync_calls | 13 | 13 | 0 |
| Prefill | sync_ms | 0.10 | 0.10 | -0.00 |
| Prefill | device_wait_events | 6 | 6 | 0 |
| Prefill | worker_union_ms | 28.16 | 26.11 | -2.05 |
| Prefill | prep_union_ms | 0.94 | 1.33 | 0.39 |
| Prefill | cpu_op_ms | 7.30 | 7.39 | 0.08 |
| Prefill | runtime_ms | 6.99 | 6.55 | -0.45 |
| Prefill | h2d_bytes | 1048 | 1048 | 0 |
| Prefill | d2h_bytes | 32 | 32 | 0 |
| Prefill | d2d_bytes | 15335424 | 15335424 | 0 |
| Decode | wall_ms | 1302.21 | 1002.25 | -299.96 |
| Decode | kernel_busy_ms | 1249.35 | 931.89 | -317.46 |
| Decode | idle_gap_ms | 49.88 | 67.37 | 17.50 |
| Decode | inner_gaps_ms | 47.69 | 65.51 | 17.82 |
| Decode | max_gap_ms | 1.51 | 2.49 | 0.98 |
| Decode | kernels | 245142 | 245142 | 0 |
| Decode | cudaGraphLaunch | 1270 | 1270 | 0 |
| Decode | cudaLaunchKernel | 7144 | 7144 | 0 |
| Decode | host_rpc | 1270 | 635 | -635 |
| Decode | host_rpc_ms | 43.58 | 27.28 | -16.29 |
| Decode | sync_calls | 1399 | 637 | -762 |
| Decode | sync_ms | 10.06 | 76.47 | 66.41 |
| Decode | device_wait_events | 762 | 762 | 0 |
| Decode | worker_union_ms | 1230.36 | 920.96 | -309.40 |
| Decode | prep_union_ms | 194.69 | 142.12 | -52.57 |
| Decode | cpu_op_ms | 278.56 | 280.46 | 1.90 |
| Decode | runtime_ms | 485.19 | 496.52 | 11.34 |
| Decode | h2d_bytes | 133096 | 133096 | 0 |
| Decode | d2h_bytes | 4064 | 4064 | 0 |
| Decode | d2d_bytes | 15215616 | 15215616 | 0 |
