# Publishing prefix hashes incrementally

A recomputed prefix hashes, while B extended the allocation's chain from the last valid publication. The CPU experiments used 16-token pages, 256-token chunks, a count pass and three separate timing passes per arm. The raw live/released signatures cover keys, page groups, reference counts and the free list. All nine scenarios passed.

| Measurement | Full-chain → incremental | Scope |
| --- | --- | --- |
| Cold 128K publication hashes / index probes | 2,101,248 → 8,192 each | Count pass |
| Cold 128K publication wall time | 2,166.964 → 55.843 ms (38.80×) | Ratio of median hook-free times |
| Cold 128K chain metadata | 0 → 67,224 bytes | Harness estimate |
| Generated growth, finish-stage hashes | 320 → 64 | 4,096 prompt plus 1,025 generated tokens |
| W4 hashes across poll and generated publication | 38,112 → 8,416 | NPU historical report, two named outer stages |
| W4-like 4-output publication hashes | 29,696 → 8,192 | CPU control, 6,176 lookup hashes in each arm separately |

With eviction pressure the incremental path recorded two epoch invalidations and 256 rescanned pages after eviction. The CPU CSV also shows deferred snapshots and interleaved requests. An earlier CPU series at 255c849 produced 2,165.214 → 53.209 ms (40.69×). Pinned records from both series have been checked. The draft's 51.39× lacks a matching source run.

On W4, poll and generated-publication wall times were 120.87 → 53.91 and 30.84 → 4.43 ms in the historical table. That table does not identify the chip for the stage times. The two reported stages exclude lookup and the direct publication entry point. W4 end-to-end output rates changed by +0.15% on B3 and −0.16% on B4 in one timed comparison per device. W3 output rates changed by +7.91% and −4.63%. Both machines reported identical complete generation. No short-output NPU timing records were recovered.

The allocation-local implementation draws on vLLM block hashing and the publication progress and epoch mechanisms in HowardYangAI's [Dory #190](https://github.com/InferMatrixLab/vllm-rlt/pull/190). The Ouro adaptation extends publication through completed generated pages.

[CPU scaling and memory](../cpu-hash-scaling.csv) · [Raw count and timing workers](../sources/cpu-hash/) · [128K measurements from both revisions](128k-run-provenance.csv) · [NPU stage breakdown](npu-stages.csv) · [NPU report](../sources/hash.md) · [Short-output host A](../sources/p109-dense-host-0a5914f.json) · [Host B](../sources/p109-dense-host-7bf4733.json)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b/benchmarks/incremental_prefix_hash.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)


The dense host control recorded 988 evictions on each arm. B recorded zero epoch invalidations and zero epoch rehashes. Those fields were unavailable on A. [Short-output protocol](https://github.com/NEMOyota/vllm-rlt/blob/72bb113dcaebf7ff3bd7a7c66da63d2d9a3c37c3/benchmarks/p109_prefill_dense.py)
