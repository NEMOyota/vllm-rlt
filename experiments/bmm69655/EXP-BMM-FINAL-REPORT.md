# EXP-BMM final report

RTX 3080 SM86, RLT 8388958 and pinned vLLM 6b013f5. Raw directory: nemo-server:/home/nemo/experiments/bmm69655.b1miNX/. All records are new unless explicitly marked historical.

1. The saved layer-6 BF16 down BMM produced 117/384 native mismatches per rank and zero with K4. K3/K4 outputs agreed. K4 differs from the correctly rounded BF16 reference in three live values for this input. Precision semantics of the FP32 up projection were preserved.
2. B=1/3, M=1–128, three seeds, displaced target rows, changed graph buffers and strided inputs passed the 768-case operator sweep.
3. The previous H100 run reported 0/384 using native BMM on this one input; new K4 measurements in this suite are SM86 only. No H100 K4 performance or invariance conclusion follows.
4. Measured CUDA Graph medians (μs) for native/K4 were 22.53/13.31 at M=6 and 6.14/13.31 at M=8. K4 is faster at width 6 and slower at width 8.
5. At widths 6 and 8, K4 took 13.31 μs versus 87.04 μs for K3, or 6.54× faster. At M=128 K4 took 33.79 μs versus native 7.17 μs.
6. The original strict failure remains in the archive. The new local first difference vanished in the matched model trace on both ranks.
   - B0/C0 differed on 31/704 generated tokens; request 5 index 55 gave [30970, 1775].
   - B1/C1 differed on 0/704 generated tokens; request 5 index 55 gave [1775, 1775].
7. Serving: 330/330 formal windows and 22/22 complete five-arm cells across two budgets. Medians use all three formal rounds per arm. See serving-comparison.csv; the ratios compare matched workload medians.
   - fixed: C1/C0 throughput retention ranges from 96.7% to 105.5% across 11 complete workloads. These are three-round medians, with no statistical significance assumption.
   - memory: C1/C0 throughput retention ranges from 96.6% to 103.7% across 11 complete workloads. These are three-round medians, with no statistical significance assumption.

| Budget | Workload | C | Native no padding | Native padded | New padded | New/native padded | New padded vs native unpadded |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed | azure | 8 | 78.5 | 207.7 | 210.7 | 101.5% | +168.5% |
| fixed | azure | 16 | 121.9 | 295.5 | 296.5 | 100.3% | +143.2% |
| fixed | azure | 32 | 204.8 | 365.2 | 366.9 | 100.5% | +79.2% |
| fixed | azure | 64 | 289.7 | 399.8 | 399.1 | 99.8% | +37.8% |
| fixed | dynamic | 16 | 180.0 | 388.4 | 410.0 | 105.5% | +127.7% |
| fixed | dynamic | 32 | 271.4 | 558.7 | 560.7 | 100.4% | +106.6% |
| fixed | dynamic | 64 | 443.5 | 753.6 | 762.6 | 101.2% | +72.0% |
| fixed | dynamic | 128 | 680.5 | 832.8 | 808.0 | 97.0% | +18.7% |
| fixed | fixed | 1 | 89.8 | 90.3 | 87.4 | 96.7% | -2.7% |
| fixed | fixed | 4 | 184.6 | 204.2 | 211.9 | 103.8% | +14.8% |
| fixed | mixed | 8 | 54.5 | 100.2 | 99.6 | 99.4% | +82.7% |
| memory | azure | 8 | 77.6 | 209.0 | 209.6 | 100.3% | +170.2% |
| memory | azure | 16 | 122.3 | 296.1 | 286.6 | 96.8% | +134.3% |
| memory | azure | 32 | 205.1 | 366.9 | 367.4 | 100.1% | +79.1% |
| memory | azure | 64 | 296.1 | 427.4 | 426.0 | 99.7% | +43.9% |
| memory | dynamic | 16 | 181.0 | 391.4 | 389.3 | 99.5% | +115.1% |
| memory | dynamic | 32 | 270.6 | 550.3 | 561.2 | 102.0% | +107.4% |
| memory | dynamic | 64 | 433.8 | 772.9 | 751.0 | 97.2% | +73.1% |
| memory | dynamic | 128 | 653.9 | 807.7 | 823.0 | 101.9% | +25.9% |
| memory | fixed | 1 | 89.6 | 90.6 | 87.5 | 96.6% | -2.3% |
| memory | fixed | 4 | 211.9 | 204.8 | 212.3 | 103.7% | +0.2% |
| memory | mixed | 8 | 58.6 | 99.9 | 99.5 | 99.6% | +69.8% |

8. The opt-in experiment is useful where bitwise consistency across these widths matters. The measured correctness scope is this checkpoint, TP2 runtime and recorded inputs; retain the default-off gate.
9. M=8 and wider rows leave substantial operator latency versus native. The K4 launch uses only two CTAs at M=6, 8 and 128. Hardware counter access was denied by the driver, so resource utilization remains an unverified explanation. Consider additional small-B measurements before developing a specialized kernel.

Limits: no H100 K4 run, no TP4 end-to-end rerun, no claim about unrelated BF16 AllReduce divergence. Operator samples were collected on a GPU with an idle service resident. Cell and individual-window output rates are not operator timings. Raw requests and failed attempts remain on the server.
