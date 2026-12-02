# Single-request profiling and performance attribution

The W1 prefix-hit comparison isolates an attention change. Both arms reused 96 tokens and processed the same 32-token suffix. Switching from Gather + SDPA to paged FIA removed the explicit attention-read gathers and scatters. In four unprofiled, same-card pairs per device, median paired TTFT fell **19.11% on 910B3 and 20.26% on 910B4**. The submitted run report records matching complete 128-token outputs for these pairs. [Ordered timings](../../optimizations/single-request-fia/w1-ordered-arms.csv) · [Run report excerpt](../../optimizations/sources/single-fia.md)

**W3 on 910B3 has matched before/after CPU, CANN and NPU timelines.** Ops-only covers target submission through token 128 and synchronized drain. Full covers the last 256 input tokens through output token 2, with shapes, memory and stacks enabled. All four runs produced identical token IDs and exit depths. [Measured W3 report and six timelines](w3-b3/results/report.md) · [Capture settings](capture-settings.md) · [Trace index](w3-b3/results/trace-index.csv)

## What changed on a cache hit

The historical comparison ran both arms at `16676c4`. A restored the earlier single-request guard. B admitted a multi-token suffix from a request that had borrowed a prefix. The legacy path selected K/V by slot, gathered Q, ran SDPA and scattered the result. The new path passed pool views, a per-layer block table and the actual Q/KV lengths to fused attention. The audit enclosed attention reads and KV writes in separate markers. [A/B switch](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_single_fia_ab.py#L42-L79) · [Read/write markers](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_single_fia_ab.py#L124-L139) · [Legacy reads](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/vllm_rlt/kernels/ascend_attention.py#L193-L217) · [FIA dispatch and arguments](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/vllm_rlt/kernels/ascend_attention.py#L353-L421)

| W1 observation | Legacy HIT → paged HIT, 910B3 | Legacy HIT → paged HIT, 910B4 |
| --- | --- | --- |
| Unprofiled TTFT, arm medians | 548.7 → 444.95 ms | 572.5 → 454.65 ms |
| Unprofiled TTFT, median within-pair difference | −96.0 ms | −116.5 ms |
| Prefill SDPA / FIA calls | 96 / 0 → 0 / 96 | 96 / 0 → 0 / 96 |
| Attention-read K/V gathers, Q gathers, output scatters | 192, 96, 96 → 0, 0, 0 | 192, 96, 96 → 0, 0, 0 |
| Decode SDPA calls in full-generation benchmark | 12,192 → 12,192 | 12,192 → 12,192 |
| Profiled submission-to-first-token window | 383.4 → 308.6 ms (−74.8) | 461.7 → 348.2 ms (−113.5) |
| Sum of inclusive host event durations | 833.1 → 592.5 ms (−240.6) | 1,028.2 → 667.3 ms (−360.9) |

There are 24 layers and four loops per prefill. The new path still maps block IDs for each layer. The report counted 112 linked device events per paged capture. Their individual durations and share of the critical path remain unverified. Nested host events overlap each other and device work. The host totals cannot be subtracted from TTFT to price the gather removal. The 12,192 decode calls come from the complete generation run. The profiler stopped after the first token. [Window results](w1-fia-window.csv) · [Inclusive accounting](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_single_fia_ab.py#L250-L308)

![First-token window duration for the two HIT routes on each device](w1-fia-first-token.png)

## Complete requests in the final performance matrix

Phase 2 compared upstream with caching off (A, `4821d47`) against the candidate with a primed cache (D, `7bf4733`). This comparison includes both skipped rows and attention routing. The figures show round 1 on both devices. Each tick comes from an actual engine-visible token, reconstructed from TTFT and the 127 successive delivery intervals. The last tick reconciles to the recorded E2E in all 32 W1/W3 timing records across A/B/C/D and both rounds. IDs, exit depths, finish reason, input hash, card and CPU affinity matched within each four-arm round. First-token delivery includes host work. Exact per-kernel phase boundaries require a trace. [Both rounds](phase2-request-timings.csv) · [Per-record source and digest](phase2-worker-index.csv)

![W1 whole request and first-token zoom, round 1](w1-token-delivery.png)

![W3 whole request and first-token zoom, round 1](w3-token-delivery.png)

| Separate phase audit, A → D | Prefill submission spans, ms | Decode submission spans, s | Host time inside model submit, s | Target allocator peak, MiB |
| --- | ---: | ---: | ---: | ---: |
| 910B3 W1 | 221.2 → 204.5 | 33.90 → 32.33 | 34.06 → 32.48 | 3,152.73 → 3,201.43 |
| 910B4 W1 | 321.2 → 220.5 | 34.23 → 34.67 | 34.50 → 34.84 | 3,152.73 → 3,201.43 |
| 910B3 W3 | 4,405.7 → 835.6 | 34.39 → 32.77 | 38.74 → 33.55 | 9,217.07 → 9,216.47 |
| 910B4 W3 | 4,559.9 → 947.0 | 33.36 → 34.85 | 37.86 → 35.71 | 9,217.07 → 9,216.47 |

Each audit sampled one target per arm. NPU event pairs surrounded model submissions. The decode column sums prelude, recurrent and coda spans. Spans can include gaps while the host issues work. Host elapsed time overlaps those spans. The peak is the PyTorch NPU allocator high-water mark after reset just before the target, including resident allocations. Pool size stayed at 384 MiB for W1 and 6,336 MiB for W3. The figures and the phase table come from separate jobs. Allocation lifetimes, transfer volume, and the cost of each removed read are unavailable. [All four arms and individual phases](phase2-phase-audits.csv) · [Event placement](https://github.com/NEMOyota/vllm-rlt/blob/adbb3c3702eb2cfcd9038ce844864579a9c8bd56/benchmarks/ascend_phase2/workload.py#L164-L179) · [Allocator sampling](https://github.com/NEMOyota/vllm-rlt/blob/adbb3c3702eb2cfcd9038ce844864579a9c8bd56/benchmarks/ascend_phase2/workload.py#L386-L396)

W3 cut scheduled rows from 4,096 to 1,024 and prefill chunks from 16 to four. Target-only output throughput rose in both A/D rounds on both devices (+9.03% to +10.31%). W1 retained one chunk. Its A/D target throughput changed by −3.47% and −0.77% on B3, and −1.03% and +3.31% on B4. The first-token gain for the isolated FIA change does not establish a W1 whole-request throughput gain. [Original paired rounds, including primer-inclusive metrics](../rounds-all.csv)

## Host gaps in the earlier cache control

A separate B3 trace at `8fed208` kept all three W1 arms on SDPA. OFF and MISS each made 96 prefill calls. Within the first-token region, the visible NPU task union was 71.94 and 71.87 ms respectively. Time without a visible NPU task grew from 305.34 to 386.31 ms. Five selected inter-layer gaps accounted for 7.36 ms of the reported 61.89 ms increase across gaps. The zoom shows the largest selected change using the reported relative timestamps. At marker 13, the next CANN launch followed the preceding visible device work by 229 µs on OFF and 525 µs on MISS. These observations locate a delay. They do not establish CPU contention, frequency changes or a per-request cache-management penalty. [Window totals](legacy-w1-first-token.csv) · [Ten sets of timestamp markers](legacy-w1-launch-markers.csv)

![Reported host marker, CANN launch and device markers in the legacy OFF/MISS control](legacy-w1-launch-zoom.png)

[Final-PR W3 collector for 910B3](w3-b3/README.md) pairs two whole-request Ops-only captures with two local Full captures, from the last 256-token prefill chunk through the second visible token, on the pinned upstream and final PR commits. The [archived measurements](w3-b3/results/report.md) show the largest change before the first token. Prefill used 1,536 SDPA calls upstream and 384 FIA calls on the primed final PR. The 127 subsequent decode iterations used 12,192 SDPA calls in each arm.
