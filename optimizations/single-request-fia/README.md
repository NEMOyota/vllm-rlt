# Paged FIA for a single prefix hit

The same checkout replayed the deb103d single-request guard in A and used the 4590d41 route in B. af9df52 added the whole-model comparison and 16676c4 extended its reporting. Both arms used seed 797543261, a 128-token output budget and a 256-token chunk. W1 used 128 input / 96 hit tokens. W3 used 4,096 / 3,072. All 16 HIT pairs matched on complete generation in the two-machine report.

| Workload | B3 paired TTFT change | B4 paired TTFT change | HIT pairs per device |
| --- | --- | --- | --- |
| W1 | −19.11% | −20.26% | 4 |
| W3 | −20.42% | −21.20% | 4 |

The W1 review includes 32 single-arm timings across both devices. In each first round A_OFF and B_OFF straddled a change in execution speed. This limits cold-path attribution. The HIT arms ran consecutively within each round. The separate independent-process control saw no comparable 2× split in one eight-card run per device. The cause of the transition in the original process remains unresolved.

| W1 reading window | Legacy → paged on B3 | Legacy → paged on B4 |
| --- | --- | --- |
| K/V gathers, Q gathers, output scatters | 192/96/96 → 0/0/0 | 192/96/96 → 0/0/0 |
| Prefill SDPA / FIA calls | 96/0 → 0/96 | 96/0 → 0/96 |
| Instrumented trace window | 383.4 → 308.6 ms | 461.7 → 348.2 ms |
| Host-inclusive measurement in trace report | 833.1 → 592.5 ms | 1,028.2 → 667.3 ms |
| Isolated 16-token-page operator path, including layer mapping | 810.5 → 271.2 µs | 812.4 → 277.3 µs |

The benchmark TTFT uses the unprofiled whole request up to the first token. Trace windows and isolated operator timings have different boundaries. All 160 operator reference pairs per chip passed the probe's tolerance. The report describes 12,192 decode SDPA calls per W1 arm and zero active blocks after drain.

[W1 ordered arms](w1-ordered-arms.csv) · [Source of recovered W1 timings](../sources/w1-round-excerpt.md) · [W1/W3 paired controls and W1 trace](../sources/single-fia.md) · [Independent-process control](../sources/single-fia-process-control.md) · [Operator fixture and timings](../sources/single-fia-operator-excerpt.md)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_single_fia_ab.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)
