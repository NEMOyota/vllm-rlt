# Reusing generated KV on the next turn

Arm A disabled caching, B published prompt pages and C also published complete pages from generated history. Two performance rounds used seed 797543261 in ABC and CBA order, on one card per round. The short turn generated 64 tokens from 128 inputs and appended 8 more inputs. The long turn generated 512 from 1,024 and appended 128. Each second turn requested 128 output tokens.

| Second turn | Prompt-only → generated hit tokens | Prefill rows | Chunks | FIA calls | TTFT arm medians B3 / B4 (ms) |
| --- | --- | --- | --- | --- | --- |
| Short | 128 → 176 | 72 → 24 | 1 → 1 | 96 → 96 | 253.13 → 227.90 / 265.68 → 249.04 |
| Long | 1,024 → 1,520 | 640 → 144 | 3 → 1 | 288 → 96 | 905.58 → 482.25 / 962.85 → 493.03 |

For the long B/C comparison, changes calculated from these TTFT arm medians are −46.75% and −48.80%. The reported median of the two paired changes is −47.07% and −48.70%. Cumulative E2E arm medians changed by +1.58% on B3 and −2.89% on B4 (after minus before). The historical E2E report also expresses percentages as time saved, which reverses the sign. The source table is preserved.

The long B/C output matched on both devices, while A diverged at second-turn token 33. Nine of ten short diagnostic seeds matched across all arms. For the exception the B token differed from A and C at position 2. Both server reports classify the full experiment DIAGNOSTIC. Recomputed BF16 states and borrowed donor states have different equality tests.

[All three arm shapes, publication and available timing medians](reported-arms.csv) · [Performance and numerical checks](../sources/generated.md)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/e9a7e39f15671c0e5e7159182be0d96b2c039d2c/benchmarks/ascend_generated_kv.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)


[Changes computed from arm medians and reported paired TTFT changes](arm-comparisons.csv)
