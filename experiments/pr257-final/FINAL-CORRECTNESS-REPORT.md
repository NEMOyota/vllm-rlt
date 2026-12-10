# PR 257 final correctness checkpoint

Production candidate 8388958. The executed TP2 cases use RTX 3080 20 GiB. No H100 window was launched in this round. This checkpoint does not supersede the historical RTX 52/56 or H100 TP2 6/6.

* Four irregular widths (3, 5, 6, 7) exercised required replay at widths (4, 8, 8, 8), on both TP2 ranks at Prelude, each of three Core passes, and Coda.
* A naturally constrained 100-block pool admitted eight 8-token requests, each requesting 88 output tokens. The calibration observed two scheduler victims at 1 and 57 committed tokens. The first subsequently appeared in 136 required-replay stage records beyond its committed history. Both running and waiting counts and KV usage returned to zero. The public preemption counter did not reflect the observed evictions.
* At temperature 0.85 the original TP2 free-generation test still diverges at indices 7, 14, 6. Turning padding OFF produced the same three first differences. At temperature 0 all three requests matched in both arms. Under an independently launched OFF physical control and ON matched history/geometry, each of two ranks matched all 181 state slices, all 39 full logits vectors and 288 sampler records for each temperature. This supports a bounded non-specificity conclusion for the tested TP2 case.
* CUDA-GDB observed an active BF16 NCCL AllReduce on rank 0 before rank 1 failed metadata binding on the same 3→4 Prelude. All monitored workers exited. GPU memory returned to 15 MiB per device 17.74 s after injection. Fresh service startup took 42.06 s; both ranks replayed exact and padded paths. The Python resource tracker reported one semaphore and three shared-memory objects to clean up at fault shutdown. No forced worker kill was used as evidence.
* The frozen CPU suite passed 569 tests and skipped 200. See EXP07.md for the initial environment failure, mutation test and CI-equivalent rerun.

Raw attempts, rejected startup configurations, traces, ranks and recovery logs persist at the manifest's RTX path. The compressed checkpoint contains per-attempt raw SHA256SUMS. Review status and remaining gates are in the matrix and readiness note.
