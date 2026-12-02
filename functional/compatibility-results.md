# Compatibility and boundaries

| Configuration | B3 | B4 | Evidence |
| --- | --- | --- | --- |
| Native BF16 Ouro, synchronous single-stream ascend_eager, full KV reservation, packed and per-row | PASS within tested scope | PASS within tested scope | Released-donor borrowing and generated-page contract nodes |
| Paged FIA routing and fallback | PASS for tested eligible batches, Q=1 and decode | Same | Per-node checkpoint tests and separate W audits; model-level DIAGNOSTIC remains |
| HTTP serving, streaming and non-streaming, early disconnect then reuse | PASS | PASS | Real checkpoint socket tests, including ascend-prefix |
| CLI switches and unsupported prefix combinations | Host-side tests | Host-side tests | Cache/FIA switches and guard tests. Async + prefix cache, multi-stream, incremental allocation and speculation remain unsupported here. |
| Other hardware | — | — | CUDA SKIP, no assigned device. ROCm was outside the run. CPU regressions are host results. |
| Official HF reference | SKIP | SKIP | Snapshot unassigned |

[Candidate and baseline NPU nodes](../regression/npu-pytest-nodes.csv) · [CPU nodes on the PR tree](../regression/final-cpu-nodes.csv) · [Actual and expected page-boundary hits](boundary-results.csv) · [Contract source](https://github.com/NEMOyota/vllm-rlt/blob/145e71f/tests/test_ascend_prefix_cache_contract.py)
