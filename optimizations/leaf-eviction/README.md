# Keeping the prefix chain reachable under pressure

Both policies received donor, independent pressure and revisit requests in the same order and used the same physical pool. The 40-block medium case used a 32-token donor with 65 output tokens, a 96-token pressure request and a 104-token revisit. The 1,792-block W3-like protocol used three 4,096-token inputs with 4,080 shared donor/revisit token IDs. The capacity of the pool determined how many of those IDs could be reused after pressure.

| Experiment | Reclaimed physical blocks per arm | Unreachable entries, LRU → leaf | Revisit hits | Prefill rows |
| --- | --- | --- | --- | --- |
| 40 blocks, two-machine report | 8 | 4 → 0 | 0 → 64 | 104 → 40 |
| 1,792 blocks, verified CPU control | 256 | 192 → 0 | 0 → 3,072 | 4,096 → 1,024 |

In the CPU control both policies evicted 64 logical entries and retained 448. Reachable entries increased from 256 to 448. The revisit took 16 versus 4 chunks and all three request histories matched. The two source workers identify a BF16 CPU run. Their time fields cannot establish an NPU speedup.

In the 40-block NPU study both rounds passed on both chips. Revisit TTFT improved when LRU ran first and increased when leaf ran first. For the W3-like NPU study the historical summary quotes −80.27% and −78.79%. The device manifests, raw rounds and absolute TTFTs remain unavailable.

HowardYangAI contributed the leaf eviction algorithm in [#217](https://github.com/InferMatrixLab/vllm-rlt/pull/217). NEMOyota adapted it to Ouro's publication lifecycle and validated it on Ascend.

[40-block NPU comparisons](../sources/leaf.md) · [Long-prefix historical NPU summary](../sources/long-leaf.md) · [CPU manifest fields, worker checksums, measurements and drain](w3-host-control.json)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/0c8a3fa912151138c12ff06e366af91ef5398f07/benchmarks/ascend_leaf_eviction.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)


In the 40-block study the reported cache-only/free counts after donor, pressure and revisit were 24/16, 40/0 and 36/4. Both arms released all active requests and blocks. The original medium-case report SHA-256 is recorded in the source excerpt.
