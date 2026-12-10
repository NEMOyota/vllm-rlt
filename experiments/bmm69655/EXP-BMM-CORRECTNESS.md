# Operator correctness on RTX 3080 SM86

The original archive and every unpacked PT file were verified. The six target members are 0, 1, 3, 4, 5 and 6 at token positions 14, 14, 11, 11, 8 and 8. The large control used a diagnostic pool of 384 blocks in the historical capture. Small and padded use 100. Every comparison checks identical live inputs and weights before execution.

Each of both ranks supplied its own weights and three input geometries. Three eager calls and three independent graph captures/replays per geometry reproduced the following live mismatch counts (384 elements per comparison).

| Implementation | Exact 6 vs exact 8 | Exact 6 vs padded 8 | Exact 8 vs padded 8 |
|---|---:|---:|---:|
| K0 PyTorch default | 117 | 117 | 0 |
| K1 reduction disabled, split-K allowed | 3 | 3 | 0 |
| K2-Lt alternative backend, both disabled | 0 | 0 | 0 |
| K3 pinned BI BMM | 0 | 0 | 0 |
| K4 vLLM #69655 | 0 | 0 | 0 |

The default-backend K2 call raised a PyTorch RuntimeError requiring cuBLASLt. Its failure log is preserved. K3 and K4 agreed on the raw outputs including both ranks; live-row FP64 comparisons are exported separately from the physical-buffer metrics. The CSV identifies signed-zero bit differences and counts nonfinite output values.

The 768 additional cases cover every M from 1 through 128, B=1/3, three seeds, real target rows, varying random neighbors, non-contiguous activation stride and transposed weights. Each compared K3/K4, a moved target against the M=1 reference, eager against graph, and replay after changing static input contents. All five mismatch counters were zero in all cases. These tests cover the down projection only. No FP32-output up kernel was introduced.

For the six live rows, K4 and K3 each differed from the FP64 result rounded once to BF16 in 3/384 values at every geometry. K0 had 3 differences at M=6 and 116 at M=8. K1 had 3 at M=6 and 0 at M=8. This separates width invariance from numerical accuracy relative to a high-precision reference.

The two extra rows in the archived padded input already contain nonfinite values (all 4,608 input elements on each dummy row for rank 0). The historical output already has 64 nonfinite values on each of these rows. No live output was nonfinite. Use the live-only 384-element metrics for numerical error; reductions of whole padded-buffer errors can be NaN. The raw integer bit-pattern checks of the complete K3 and K4 buffers still agree.
