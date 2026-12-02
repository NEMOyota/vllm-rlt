# Priming just the shared prefix

This is a benchmark strategy on the complete-tail runtime. The two arms used either the full 4,096-token donor or its 3,072-token shared prefix. Each primer generated one token. The target, seed, pool, full-tail policy and execution backend were fixed.

| Metric | Full donor | Shared-prefix donor |
| --- | --- | --- |
| Primer prefill rows / chunks / published pages | 4,096 / 16 / 256 | 3,072 / 12 / 192 |
| Target hit tokens / prefill rows / chunks / FIA calls | 3,072 / 1,024 / 4 / 384 | 3,072 / 1,024 / 4 / 384 |

Both AB and BA pairs passed on each device. Primer time fell in all four pairs. Including the primer, latency to the target's first token fell by 10.96–26.74% on B3 and 21.02–21.45% on B4. Inclusive end-to-end latency rose in the second pair on both devices (+2.28% and +5.04%). The target supplied a full 128-token generation in every arm.

[Before/after primer, TTFT, TPOT, E2E and reported inclusive changes](../sources/primer.md)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/0d0a2126d7cab936dbb40327656bf05eb53eb2aa/benchmarks/ascend_full_tail.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)
