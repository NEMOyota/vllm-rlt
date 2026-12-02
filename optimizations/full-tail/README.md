# Publishing the last fully written prompt page

The experiment compared the old donor-side publication guard against complete-page publication in the same 0efa443 checkout. Implementation 3f246db kept the consumer lookup bound, so an identical prompt still computes its last input token. The 3,072-token primer had zero hits. The target had 4,096 input and 128 output tokens. Both arms used the same KV pool and paged attention.

| Metric | Legacy | Complete tail |
| --- | --- | --- |
| Published / borrowed logical pages | 191 | 192 |
| Hit tokens | 3,056 | 3,072 |
| Target prefill rows / chunks | 1,040 / 5 | 1,024 / 4 |
| Target prefill FIA calls | 480 | 384 |

The FIA counts follow from the passed attention-route assertion for every chunk, 24 layers and four depths. One additional 16-token page removed a short fifth dispatch. The test checks every required writer plane, borrowed page identity, reference counts, completion events and drain. Both paired full outputs matched on each device. B3 TTFT fell by 23.81% and 17.18%, and B4 by 17.76% and 17.45%. B3 primer time increased by 6.62% in the second round.

[Both rounds, four timing metrics and original checks](../sources/full-tail.md)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/0efa44362e82d0fedb23663996674a0f6b56c504/benchmarks/ascend_full_tail.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)


The published producer and consumer limits can be checked in [the KV cache manager](https://github.com/NEMOyota/vllm-rlt/blob/0efa44362e82d0fedb23663996674a0f6b56c504/vllm_rlt/core/kv_cache_manager.py). The boundary and partial-write cases are covered in [the pinned regression tests](https://github.com/NEMOyota/vllm-rlt/blob/3f246db5dc08692110333da095e214b8c0eb2af4/tests/test_prefix_growth.py).
