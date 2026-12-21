# Inkling TP4 · Joint performance and reply rotation

[Review guide](../MERGE-REVIEW.md) · [中文导读](../MERGE-REVIEW.zh-CN.md) · [中文热力图](tp4-joint-zh.png) · [Original #257 TP4 comparison](../README.md#four-gpu-check)

**The combined stack beat native TP4 on the three concurrent loads.** At C1, rotating replies brought throughput within 5% of native, but the slowest requests still took longer per output token. W1 TPOT P95 was 5.57 ms on F-striped and 5.67 ms on G2-striped, versus 4.77 ms on native. Each striped configuration cleared 19 of the 20 comparisons below. F-loop cleared 17.

**Rotation worked on four ranks.** Switching only the reply policy on F raised median throughput by 8.7% on W1, 1.1% on W4, 4.4% on Mixed C8 and 14.7% on Dynamic C128. I would keep it opt-in. Mixed C8 TPOT P95 rose 22.7% and Dynamic C128 TPOT P95 rose 8.2%. The 1.1% W4 gain is small relative to run-to-run variation.

**Adding #294 helped most on W4.** Throughput rose from 496 to 563 tok/s and TTFT P95 fell from 7.25 to 6.27 s. On Dynamic C128, F-striped was faster and G2-striped took 24.2% longer at TTFT P95. These four workloads supplement the [TP2 policy study](../QUALIFICATION.md).

![TP4 scores for the default and striped executors on four workloads](tp4-joint-en.png)

I used a single four-H100 SXM node with NV18 links, Inkling-2 Mini VarLoop, BF16, three Core passes, independent per-pass KV and async depth 2. Native used vLLM `6b013f5` with MP and its own graph policy. Both F services used `61466c5` (#257 + #292 + #293). G2-striped used `48cb5a0` with #294's default running-first policy. The RLT services shared identical explicit graph settings, including the 72-token bucket and FULL prefill capacities.

The [earlier #257-only test](../data/padding/tp4-comparison.csv) used 55 graphs per rank and [7,930 KV tokens](../data/padding/resources.csv). I reproduced that capacity with a native probe, then raised all four services to 5,504 blocks for 14,208 reported tokens. Each RLT rank joined the same 185-graph inventory. The change in KV capacity, capture plan and code makes the matched TP4 native service the right baseline for this run.

## Measurements

Throughput scores use stack/native, latency scores use native/stack. W1 uses 128/128 at C1 × 64 requests. W4 uses 4096/128 at C32 × 64. Mixed C8 and Dynamic C128 use the frozen barrier workloads. Each entry is the median of three window statistics. Latencies are in milliseconds. The count in the last column covers output throughput and P50/P95 for both TTFT and TPOT. I applied the same 95% reference to the two barrier workloads for context.

| Load | TP4 | tok/s | vs native | TTFT P50 / P95 | TPOT P50 / P95 | ITL P95 | E2E P95 | ≥95% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | Native | 202.13 | — | 27.09 / 31.21 | 4.76 / 4.77 | 5.02 | 635.97 | — |
| W1 | F-loop | 176.79 | 87.5% | 26.54 / 29.36 | 5.46 / 5.69 | 6.79 | 749.07 | 2/5 |
| W1 | F-striped | 192.20 | 95.1% | 23.92 / 26.79 | 5.00 / 5.57 | 5.38 | 731.76 | 4/5 |
| W1 | G2-striped | 192.87 | 95.4% | 25.86 / 29.49 | 4.95 / 5.67 | 5.63 | 748.34 | 4/5 |
| W4 | Native | 224.99 | — | 9,396.86 / 16,283.02 | 65.42 / 67.35 | 71.18 | 24,613.75 | — |
| W4 | F-loop | 490.46 | 218.0% | 3,865.22 / 7,357.15 | 32.10 / 33.79 | 58.04 | 11,623.21 | 5/5 |
| W4 | F-striped | 495.69 | 220.3% | 3,853.59 / 7,250.17 | 31.65 / 34.07 | 56.62 | 11,414.24 | 5/5 |
| W4 | G2-striped | 562.88 | 250.2% | 3,555.99 / 6,265.06 | 25.84 / 26.46 | 28.64 | 9,595.79 | 5/5 |
| Mixed C8 | Native | 206.68 | — | 809.30 / 1,002.11 | 15.32 / 50.35 | 67.60 | 1,590.68 | — |
| Mixed C8 | F-loop | 301.15 | 145.7% | 248.12 / 415.64 | 11.35 / 26.67 | 32.27 | 1,025.30 | 5/5 |
| Mixed C8 | F-striped | 314.36 | 152.1% | 157.70 / 395.83 | 12.84 / 32.73 | 34.23 | 1,009.28 | 5/5 |
| Mixed C8 | G2-striped | 331.60 | 160.4% | 165.87 / 403.41 | 11.41 / 21.74 | 25.68 | 951.69 | 5/5 |
| Dynamic C128 | Native | 2,279.14 | — | 563.81 / 822.30 | 24.51 / 61.98 | 165.94 | 1,070.27 | — |
| Dynamic C128 | F-loop | 3,171.48 | 139.2% | 252.64 / 406.10 | 17.80 / 27.76 | 48.50 | 753.57 | 5/5 |
| Dynamic C128 | F-striped | 3,637.84 | 159.6% | 177.37 / 300.01 | 18.48 / 30.05 | 58.54 | 669.28 | 5/5 |
| Dynamic C128 | G2-striped | 3,524.52 | 154.6% | 244.57 / 372.71 | 17.38 / 30.30 | 64.64 | 680.14 | 5/5 |

## What changed with reply rotation and scheduling

These are changes in raw medians. Higher throughput and lower latencies are favorable. F-loop and F-striped share the same revision. G2-striped adds #294 to F-striped. Each arm ran in a separate process, with three windows per load and one launch per measured arm.

| Load | Change | Throughput | TTFT P95 | TPOT P95 | ITL P95 | E2E P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W1 | Rotate replies | +8.7% | -8.8% | -2.1% | -20.7% | -2.3% |
| W4 | Rotate replies | +1.1% | -1.5% | +0.8% | -2.5% | -1.8% |
| Mixed C8 | Rotate replies | +4.4% | -4.8% | +22.7% | +6.1% | -1.6% |
| Dynamic C128 | Rotate replies | +14.7% | -26.1% | +8.2% | +20.7% | -11.2% |
| W1 | Add #294 | +0.3% | +10.1% | +1.9% | +4.6% | +2.3% |
| W4 | Add #294 | +13.6% | -13.6% | -22.4% | -49.4% | -15.9% |
| Mixed C8 | Add #294 | +5.5% | +1.9% | -33.6% | -25.0% | -5.7% |
| Dynamic C128 | Add #294 | -3.1% | +24.2% | +0.8% | +10.4% | +1.6% |

## TP4 versus earlier TP2 runs

Rates below are total output tok/s on each node. The TP2 services reported 13,919 usable KV tokens with 3,072 blocks. TP4 reported 14,208 tokens with 5,504 blocks. This compares different launches and nodes. Only the rows sourced from [Study 03](../data/pr4/medians.csv) share the frozen PR builds. [Study 01](../data/tp2/cells.csv) used earlier F and G2 trees. I found no matched F-loop TP2 run in these studies.

| Load | Stack | TP2 source | TP2 | TP4 | TP4 / TP2 |
| --- | --- | ---: | ---: | ---: | ---: |
| W1 | Native | Study 03 | 172.17 | 202.13 | 1.174× |
| W1 | F-striped | Study 03 | 179.54 | 192.20 | 1.070× |
| W1 | G2-striped | Study 03 | 179.62 | 192.87 | 1.074× |
| W4 | Native | Study 03 | 192.56 | 224.99 | 1.168× |
| W4 | F-striped | Study 03 | 430.87 | 495.69 | 1.150× |
| W4 | G2-striped | Study 03 | 510.00 | 562.88 | 1.104× |
| Mixed C8 | Native | Study 01 | 192.56 | 206.68 | 1.073× |
| Mixed C8 | F-striped | Study 03 | 301.46 | 314.36 | 1.043× |
| Mixed C8 | G2-striped | Study 03 | 303.90 | 331.60 | 1.091× |
| Dynamic C128 | Native | Study 01 | 2,333.73 | 2,279.14 | 0.977× |
| Dynamic C128 | F-striped | Study 01 | 3,185.73 | 3,637.84 | 1.142× |
| Dynamic C128 | G2-striped | Study 01 | 3,174.02 | 3,524.52 | 1.110× |

## Launch and evidence checks

| TP4 | Executor | Blocks | KV tokens | Ready (s) | Memory at readiness, MiB by rank | Graphs/rank | Exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native probe | mp | 3072 | 7930 | 234.53 | 10039 / 10039 / 10039 / 10039 | 35 PW + 19 FULL | 0 |
| Native | mp | 5504 | 14208 | 75.18 | 11255 / 11255 / 11255 / 11255 | 35 PW + 19 FULL | 0 |
| F-loop | Loop (auto) | 5504 | 14208 | 75.20 | 11515 / 11515 / 11515 / 11515 | 185 | 0 |
| F-striped | StripedLoop | 5504 | 14208 | 76.19 | 11515 / 11515 / 11515 / 11515 | 185 | 0 |
| G2-striped | StripedLoop | 5504 | 14208 | 80.19 | 11515 / 11515 / 11515 / 11515 | 185 | 0 |

[48 windows](../data/tp4-mini/windows.csv) · [Medians and scores](../data/tp4-mini/medians.csv) · [Within-stack changes](../data/tp4-mini/contrasts.csv) · [Launch arguments](../data/tp4-mini/commands.json) · [Readiness](../data/tp4-mini/resources.csv) · [Rank inventories](../data/tp4-mini/inventory.txt)

[Reply rank by pass](../data/tp4-mini/receipts.csv) · [Observed executors and scheduling](../data/tp4-mini/routing.json) · [Profile index](../data/tp4-mini/profiles.csv) · [Study 03 sources](../tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch)

### How to read the results

- I measured 48 unprofiled windows, covering 3,168 requests and 231,372 output tokens. All requests completed at the requested length. The preemption counters were flat on every W4 window, including the benchmark warmups.
- Native Dynamic C128 ran at 2,279, 2,282 and 902 tok/s. I retained the slow window. In the native arm, our shared client saw merged tokens on 360/384 requests, leaving just 24 for single-token ITL, versus 384 for both striped arms. I would avoid comparing that row's ITL P95 directly. The W client reports intervals without per-event token IDs. On W4, the expected interval count matched on 192/192 native, 70/192 F-loop, 78/192 F-striped and 192/192 G2-striped requests. The table retains the benchmark's ITL output.
- Each service ran a separate W1 trace on every rank. On F-loop, rank 0 handled all 640 replies. With rotation, the counts were 259/127/127/127 on both trees. All 128 sampling replies stayed on rank 0. I checked the 640 pass markers against each RLT worker trace, including the first decode step. G2 had both lookahead and running-first enabled. These checks cover a short, healthy run. Fault recovery and prolonged service were outside this test.
- The initial F-loop guard stopped before sending a request because the auto-executor logger suppressed INFO. I preserved that failed run and its nonzero aggregate exit. A CLI resolution check showed the automatic switch from MP to LoopMultiprocExecutor. I enabled INFO for that logger and measured F-loop after the other configurations, with the same arguments apart from the port. The other 36 windows ran once, in native, F-striped, G2-striped order. All four measured services and the four isolated profile services exited cleanly. The F-loop profile requested the executor explicitly because instrumentation disables automatic selection.
- Each W measurement used the pinned benchmark, eight warmups, seed 0, temperature 0, unlimited arrival rate and ignored EOS. For Mixed C8 and Dynamic C128 I used one warmup and three measured barriers with the [original requests](../data/tp2/requests.csv). Three windows per service capture within-launch variability. Reversing the launch order would be useful before changing the default.
