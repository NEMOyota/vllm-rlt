# Multi-request FIA routing report
The historical paired server report used three BF16 full-model rounds per machine. On c4_h1, all hits and generated outputs agreed. On the mixed case all three rounds diverged at request 1, token 1 (120 → 126). The original combined report marked each machine FAIL on the mixed case. This is a separate experiment from Phase 2.

| Workload | NPU | Legacy / paged attention calls | Legacy / paged TTFT P50 ms | Legacy / paged output tok/s |
| --- | --- | --- | --- | --- |
| c4_h1 | B3 | 384 SDPA / 96 FIA | 438.0 / 210.6 | 16.93 / 18.83 |
| c4_h1 | B4 | 384 SDPA / 96 FIA | 477.8 / 225.5 | 15.53 / 16.97 |
| Mixed | Both | 288 SDPA / 96 FIA | Per-device absolute values unavailable | Per-device absolute values unavailable |

These values were transcribed from the historical two-machine report. The original three per-round JSONs per machine are unavailable in this archive. [Source harness](https://github.com/NEMOyota/vllm-rlt/blob/0121044/benchmarks/ascend_varlen_prefill.py)
