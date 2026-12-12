# RTX 3080 TP2 Mixed C8 warmup

A is `808cff9` and B is `ceeaf2d`. Both enable controller BI BMM. The only change is dedicated BMM warmup. The [trial index](trials.csv) identifies three independent empty-cache starts per arm, one pilot and two compiler diagnostics. Formal measurements exclude pilots and diagnostics.

| Metric | A | B |
|---|---:|---:|
| First-window P95 ITL | 240.9 ms | 164.8 ms |
| First-window P99 ITL | 4,534.2 ms | 1,772.9 ms |
| First-window gaps above 500 ms | 21 / 1,032 | 30 / 1,032 |
| First-window BMM compile misses per rank, separate diagnostic | 2 | 0 |
| Conditioned median output tok/s, separate run | 59.6 | 56.7 |

[Cold windows](windows.csv) use the median of three per-window percentiles. Gap counts pool the three first windows. The [compiler trace](compiler.csv) still shows other kernels compiling. [Missing keys](two-added-keys.json) and [Triton signatures](history-sigs.json) explain the specialization difference. [A](A3-operator-check.json) and [B](B3-operator-check.json) record the independent operator probes.

[Conditioned throughput](conditioned-windows.csv) uses one independent service per arm, two conditioning windows, then three measured windows. The observed −4.9% cannot establish a persistent regression or performance equivalence. This experiment is separate from the last window of each cold-start trial.

All [144 formal request replays](greedy.csv) matched their A0 token sequences. [Resources](resources.csv) show 55 graphs and 210 MiB of graph memory per rank, 3,072 blocks and 13,919 effective KV tokens per TP2 service.
