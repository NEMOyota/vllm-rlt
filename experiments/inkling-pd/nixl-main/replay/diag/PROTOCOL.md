# #261 predeclared 1P1D protocol

I compare pinned vLLM 6b013f57739fd3d7d3d009921b5391b27825cc49 with private RLT 59f7df4b0b79c5cd16333c4e059cc67dbb60b81d (Plugin2 24ef763). This tests fixed-depth Inkling, with one TP1 P and one TP1 D on two H100 SXM GPUs. No BI BMM, TP graph executor, PD+TP, DP, PP, RDMA, speculation, prefix sharing or asynchronous scheduling. Both endpoints are private. I use a single shared SSD checkpoint, BF16, three passes, seed 0, greedy, 512-token chunks, 32 sequences and 16,384 static hybrid blocks per GPU. I check actual cache ownership and capture inventory on each engine.

| Arm | P policy | D policy | Comparison |
|---|---|---|---|
| A | Native PIECEWISE | Native dense FULL | Compare G with A |
| S | Native PIECEWISE | Native sparse FULL | Compare F with S |
| B | Eager | Eager | Reference for RLT |
| C | Eager | Sparse exact | C/B isolates D exact |
| D | Eager | Sparse padded | D/C isolates D padding |
| E | PIECEWISE exact | Sparse exact | E/C isolates P exact |
| I | PIECEWISE exact | Sparse padded | I/E isolates D padding with P exact. I/D tests P exact. |
| F | PIECEWISE padded | Sparse padded | F/I isolates P padding. F/D measures both P changes. |
| G | PIECEWISE exact | Dense exact | G/E tests D inventory density |
| H | Two independent RLT colocated replicas | FULL_AND_PIECEWISE | Round-robin on two GPUs, same total client concurrency |

Native uses its built-in scheduling and graph policy. Control the requested capture sizes rather than forcing native execution into RLT's fallback semantics. P sizes [128,256,384,512]. D sparse [1,2,4,8,12,16,24,32] or dense 1 through 32. H uses both lists with dense decode.

* G/A and F/S are preselected comparisons, with H as the two-GPU deployment control. Five 14-case RFC #236 fixed-loop matrices, seed zero. W1–W5 use the pinned random dataset and ignore EOS. W6/W7 use our newly frozen public ShareGPT input, the same first 64 and all 256 verified token arrays, EOS allowed, output capped at 512. These inputs do not establish a match to older community text. The client uses HTTP token IDs and explicitly forwards native handoff parameters, instead of running a single endpoint bench against a split service.
* Eight warmups of the first prompt at each W window's concurrency, then three independent request batches per cell on one warm service pair. The second round reverses workload order. Warmups, client checks, profiling, observations and audit restarts are outside official windows. See matrix.json for order and identity. Times include P, routing, transfer and D. TTFT uses the first token delivered by P, TPOT includes the handoff and ITL excludes entire streams with multi-token events. Report their coverage.
* Preserve scheduled exposure, observed failures, successes and real output tokens. Medians of three per-window outputs/s and three per-window TTFT/TPOT P50/P95. Do not pool requests. Candidate/native for throughput, native/candidate for latency. Test each of the five ratios per row against 95% without rounding. A failed or missing window cannot pass a row. ITL, TT8, first decode interval, E2E, GPU use, graphs, transfer counts, NIXL bytes and duration are supplementary. A finite batch with an offered rate remains capped at eight concurrent clients.
* Every RLT policy has three rounds of short C1/C3/C5/C8, 4096/128 and 1024/512 C8, mixed lengths, 4 and 16 offered requests/s. Five primary arms also run the remaining original shape points including C4. No selection based on performance.
* Profile each endpoint separately in a single synchronized request on dedicated services for B/A/G/F. H profiles the single replica taking the request. Capture 128/8 and 4096/8, CPU+CUDA operator-only and full (stack, shapes, memory). Diagnostic output, hooks and profiler times never contribute to benchmark results.
* Live transfer checks use six lengths including 512/513. Compare all owner digests on P against D before its first real forward. Compare local free outputs and whole logits independently. The forced-history arm overwrites sampling choices after hashing the original logits. A different physical batch can change floating point results. Record differences without waiving them. Non-target pages are sampled on the full-size run. A separate 1024-block lifecycle probe checks every unaddressed page during a single import.
* Only a real NIXL PROC poll started after the scheduler accepts cancellation counts as in flight. A late DONE is insufficient. Distinguish controller-requested cancellation via finish_requests, client disconnect, controlled deadline and a pre-submit setup error from a spontaneous fabric failure. Preserve every attempt. Reuse after release and successor success are required.

Run from SSD with bash run.sh <unique-id> or add --resume-ssd only for an existing verified restore. Use --arms for a failed startup or diagnostic, retain every prior attempt and never repeat because of an unfavorable measurement. The staging driver keeps all CSV derivation offline.

## Profile-only addendum

The first attempt on 59f7df4 failed when torch profiling reached a zero-token
transfer control step without iteration_details. This diagnostic copy adds only
the empty IterationDetails annotation for control steps. The benchmark campaign
continues on unmodified 59f7df4, and the launcher refuses to run formal arms in
this copy. See the controller hash in version.json. No source in vLLM is changed.

I added a paired native sparse audit, traces for the actual first W1 and W3
requests (128 and 4096 tokens with an output budget of 128, 8 warmups), plus
per-role worker markers, sampling timestamps, affinity, parameter dtype, hidden
dtype, physical cache details and matmul flags. I retain the original eight-token
micro-traces to separate startup work from the subsequent 127 decode tokens.
The original dataset and all 555 benchmark windows are unchanged.
