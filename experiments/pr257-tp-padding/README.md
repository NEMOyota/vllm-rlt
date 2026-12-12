# Inkling Direct decode · TP padding results for [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257)

On H100 TP4, padding improved throughput over sparse exact capture in 16 of 18 cases. It retained 99.0% of dense throughput at the median and saved 838 MiB of graph storage per GPU. Dynamic C64 lost 0.7% at 90% memory and 1.0% with fixed KV. The gain depends on how often the workload misses exact buckets.

## What was measured

| H100 SXM 80 GB | Windows | C faster than A | C/A | C/B | C/D | Dense → padded graph MiB/GPU | Dense → padded KV tokens at 90% |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP2, separate runs | 162 + 54 | 17/18 | 1.43× | 100.1% | 94.5% | 932 → 138 | 276,425 → 280,050 |
| TP4, one campaign | 216 | 16/18 | 1.47× | 99.0% | 92.3% | 978 → 140 | 338,281 → 342,577 |

- A uses sparse exact capture, B uses dense exact capture, C uses sparse capture with padding, D uses native vLLM. Sparse widths are powers of two through 128. Dense covers 1–128. RLT counts 55 vs 655 graph entries per rank, including the other capture entries. Native counts graphs at a different granularity.
- TP4 uses [8388958](https://github.com/NEMOyota/vllm-rlt/commit/8388958292cc0fad05e630ef9bfb8dc3550108a2). TP2 controls A/B/D come from [74cbb73](https://github.com/NEMOyota/vllm-rlt/commit/74cbb7363e616e41691ca4f61d158af3e96f6a28). Both C startups on that revision [failed eligibility](tp2-before-fix.json). Only C was rerun after the layout fix in 8388958. Treat TP2 as a cross-run reference. The performance runs exclude the separate cancellation fix and BI BMM.
- vLLM 0.35.0rc0 at `6b013f57739fd3d7d3d009921b5391b27825cc49`, `thinkingmachines/TML-d24-varloop-research` at `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`. BF16, three passes, independent KV, async scheduling, chunked prefill, no prefix caching or speculation.
- Mixed C8, [Azure trace](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md) lengths with synthetic IDs at C8/16/32/64 and synthetic dynamic C16/32/64/128. Compare 90% GPU memory and 13,919 effective KV tokens separately. The fixed pool uses 3,072 blocks at TP2 and 5,392 at TP4.
- Each TP degree has 8,832 completed requests, 316,936 output tokens and zero failed requests in timed windows. Each cell is the median output tokens/s of three unprofiled rounds after warmup. Take C/A, C/B and C/D within each workload and budget, then the unweighted median of the 18 ratios. These are descriptive comparisons, not significance tests or RFC parity scores. Azure lengths vary across rounds. Compare matching round IDs.
- [Recompute](summarize.py) with `python3 summarize.py` in this directory. The script checks round coverage, per-round request and output counts, failures and required tensor comparisons. It regenerates [all 36 comparisons](comparison.csv) from [TP2 windows](tp2-windows.csv) and [TP4 windows](tp4-windows.csv). These are window summaries, not individual token traces.

## Where the gain comes from

In the [separate TP4 Mixed C8 diagnostic](tp4-mixed8-trace.json), at 90% memory each rank recorded 190 eager dispatches out of 627 in A, 0/624 in B and 0/622 in C. At fixed KV the counts were 195/636, 0/632 and 0/627. The diagnostic includes all recorded stages. Its schedule can differ from the timed windows. The padded physical width increases row-dependent work, including collective payloads, by up to 60% for 5→8.

| TP4 · 90% memory | A | B | C | D |
|---|---:|---:|---:|---:|
| mixed8 | 82.0 | 168.2 | 165.8 | 202.9 |
| azure8 | 110.2 | 294.2 | 298.3 | 330.7 |
| azure16 | 183.9 | 447.1 | 450.7 | 407.9 |
| azure32 | 311.5 | 472.4 | 469.1 | 536.3 |
| azure64 | 465.8 | 498.1 | 483.2 | 565.5 |
| dynamic16 | 278.7 | 566.6 | 508.0 | 536.3 |
| dynamic32 | 430.5 | 630.4 | 563.4 | 546.8 |
| dynamic64 | 607.2 | 616.1 | 603.2 | 680.2 |
| dynamic128 | 590.3 | 610.1 | 680.3 | 625.9 |

Graph memory measures capture storage, not peak GPU memory. See [TP2 resources](tp2-resources.csv) and [TP4 resources](tp4-resources.csv) for rank-level data. Total startup time includes other work. The 90% TP4 C service took 238.6 s to start vs 84.2 s for B, despite shorter graph capture. These single starts do not establish a startup speedup.

## Latency and repeatability

At 90% memory, TP4 Mixed C8 P95 TPOT fell from 100.4 ms (A) to 59.7 ms (C), vs 56.5 ms native. On Azure C64 the corresponding values were 129.2, 129.8 and 82.2 ms. These are medians of three window P95s. Higher throughput does not guarantee better tail latency.

[Dynamic C128](c128-windows.csv) has 12 historical rows already counted above and 12 new C/D windows. Separate service starts used a single C128 warmup in the retest. At 90% memory the C/D medians were 680.3/625.9 tok/s originally and 818.8/606.9 on retest. With fixed KV they were 625.2/666.2 and 593.5/607.0. Keep the runs separate. One original native round had only 5/128 valid ITL requests and one retest C round had none. [Coverage](c128-itl.csv) excludes the entire request from ITL if a streamed event carried multiple token IDs. Throughput still counts those tokens. Do not infer per-token device timing from these client intervals.

## Correctness and scope

- On 8388958 the [TP2 checks](tp2-checks.json) covered 10 required comparisons with 119,640 entries and the [TP4 checks](tp4-checks.json) covered 28 with 415,968 entries. No required keys were missing or unequal. These totals count saved tensor entries across ranks, not independent requests.
- [RTX 3080 Phase B](https://github.com/NEMOyota/vllm-rlt/tree/ae8a2040e9ef27668c54003eda5dc3d5fc419c5a/experiments/rtx3080-phase-b) recorded 52/56. [Follow-up controls and NCCL failure injection](https://github.com/NEMOyota/vllm-rlt/blob/c1427a2098ef0d7ee5522af9398bea715c86ab38/experiments/pr257-final/FINAL-CORRECTNESS-REPORT.md) retain strict free-generation differences and IPC cleanup warnings. [Numerical investigation](https://github.com/NEMOyota/vllm-rlt/blob/56f57fc0590eb1fdac7d1b8321eaf8b194ead9c2/experiments/pr257-exp02-remaining-causal/EXP02-REMAINING-CAUSAL-REPORT.md) found width-sensitive BF16 BMM and AllReduce. Matching physical widths and token histories isolates state ownership. It does not guarantee identical generation across widths.
- [Async cancellation](https://github.com/NEMOyota/vllm-rlt/blob/c1427a2098ef0d7ee5522af9398bea715c86ab38/experiments/pr257-final/EXP05-PLACEHOLDER.md) exposed an outstanding placeholder with padding off and on. [#268](https://github.com/InferMatrixLab/vllm-rlt/pull/268) handles that independently. See the [qualified dispatch contract](https://github.com/NEMOyota/vllm-rlt/blob/8388958292cc0fad05e630ef9bfb8dc3550108a2/docs/cuda-graphs.md#experimental-direct-tp-decode-padding).

AI assistance was used to extract, check and summarize the archived results.
