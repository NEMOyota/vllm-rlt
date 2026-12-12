# H100 TP4 BMM compile-key audit

[Provider](https://github.com/NEMOyota/vllm-rlt/blob/ceeaf2db7b6a98677667b28b3108ea2002b6c610/vllm_rlt/ops/batch_invariant_bmm_warmup.py) · [Shared launch helper](https://github.com/NEMOyota/vllm-rlt/blob/ceeaf2db7b6a98677667b28b3108ea2002b6c610/vllm_rlt/ops/batch_invariant_bmm.py) · [Worker registration](https://github.com/NEMOyota/vllm-rlt/blob/ceeaf2db7b6a98677667b28b3108ea2002b6c610/vllm_rlt/worker/model_runner.py)

The provider derives dtype, shape, stride and pointer alignment from each loaded weight view. It enumerates M through the larger of the scheduled token budget and maximum graph width. Both paths use `_bmm_launch_config` on the worker device. The native `JitWarmupRegistry` deduplicates the resulting specializations.

In this deployment, two distinct layouts × 512 row counts produced 1,024 candidates on each rank. The probe compared the key sets generated from real tensors and warmup metadata, asserted equality, and logged the counts and 12 additional replay checks per rank in [validation.json](operators/validation.json). The audit records counts and hashes of outputs. [Compiler events](bmm-compile-events.csv) give the concrete compiled keys.

A tile match alone cannot establish coverage. In the [RTX 3080 IR](../rtx3080/history-sigs.json), `2673ce6374ec` and `6146b28ad60f` use the three-stream layout, and `ca6a9c80d159` and `de0e4a254edc` use the one-stream layout. Within each pair, the 64 × 32 × 64 tile, four warps and four stages match. The first key accepts generic M and the second specializes on divisibility by 16.

| Cold run, BI BMM on | Ready time | Before ready per rank | Serving misses per rank | Serving compile time per rank |
|---|---:|---:|---:|---:|
| W0, binding only, `808cff9` | 96.26 s | 12 | 6 | 917–936 ms |
| W1, dedicated warmup, `ceeaf2d` | 96.23 s | 18 | 0 | 0 ms |

One start per arm. [Per-rank totals](jit.csv) include other kernels that still compiled. Timings can overlap across ranks. The startup measurements do not establish a startup speedup.

Compiler timestamps are relative to service readiness. The serving interval ends at the recorded `stop_ns` of each compiler audit. We kept events after that cutoff as `diagnostics`. W1 then ran separate validation and operator probes, with six further misses and eight hits per rank outside the serving interval. They are excluded from the serving counts. No compiler probe ran in the 192 formal throughput windows.
