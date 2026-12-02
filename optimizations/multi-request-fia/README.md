# Paged FIA for a mixed prefill batch

Both arms had prefix caching and the same target batch. Legacy executed Torch SDPA and paged executed fused infer attention (FIA) over packed query rows. The harness reserves 128 spare physical blocks plus four times the sum of the per-request pages covering KV and the output budget. The default generation budget was 16. The original invocation is unavailable.

| Case | Legacy → paged | B3 TTFT P50 | B4 TTFT P50 | Output |
| --- | --- | --- | --- | --- |
| c4_h1 | 384 SDPA → 96 FIA | 438.0 → 210.6 ms | 477.8 → 225.5 ms | All three rounds matched on each device |
| mixed | 288 SDPA → 96 FIA | Absolute times unavailable | Absolute times unavailable | 120 → 126 at request 1, token 1 in all three rounds on each device |

The c4_h1 arm medians give 51.92% and 52.80% lower TTFT. The reported median paired TTFT savings were 221.6 and 238.3 ms. Its reported paired throughput gains were 6.45% and 7.31%. The absolute throughput arm medians were 16.93 → 18.83 and 15.53 → 16.97 tok/s. The mixed timing summary quoted 344–376 ms saved and roughly 1.1% more throughput. The source did not separate these mixed timing figures by device. The original two-machine result was FAIL on mixed.

[Q/KV and hit lengths](workloads.csv) · [Reported absolute metrics](reported-metrics.csv) · [Historical server report](../sources/multi-request.md)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/01210448bbbfb857dc06a875e7ae981b7f57df3e/benchmarks/ascend_varlen_prefill.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)

The paired savings and mixed timing range above were transcribed from the supplied 0121044 two-machine result summary. Full per-round token arrays and machine-specific mixed timing statistics would require the original benchmark JSONs.
