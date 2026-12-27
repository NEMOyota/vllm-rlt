# TP2 dispatch, Core reuse and graph coverage in [PR #292](https://github.com/InferMatrixLab/vllm-rlt/pull/292)

I tested dispatch and input reuse with the normal graph inventory, then isolated one change to graph selection with deliberately limited FULL coverage. The two comparisons answer different performance questions. [Reproduce the measurements](REPRODUCE.md) · [Review map](REVIEW.md) · [Revision and source digests](versions.json) · [Checksums](SHA256SUMS.txt)

| ID | Revision | What ran |
|---|---|---|
| A | `1cc7895` | Upstream baseline, including the merged PD changes |
| B | `02265f1` | Earlier #292 implementation rebased on A, used to isolate the review changes |
| C | `16616e5` | First three commits of #292, with serialization, fused async dispatch and Inkling FULL decode input reuse |
| J | `92fe795` | C plus the TP FULL miss change. The reviewed fourth commit `2e18a92` adds documentation and tests. Its `vllm_rlt/` and `pyproject.toml` match J byte for byte. |
| X | `4cb05ec` | Separate experiment with prefill and mixed input reuse, excluded from #292 |

## Which result applies to my configuration?

Both H100 tests used the same two H100 SXMs, TP2, Inkling-2 Mini VarLoop, three Core passes, independent KV, async depth 2, a 512-token budget and 3,072 blocks. The checkpoint uses 20 NVFP4 and four MXFP8 expert layers. I measured BF16 activations, attention cache and Short Conv state. See the [environment](h100/environment.json), [commands](h100/launches.json), [plan](h100/matrix.json) and [rank checks](h100/readback/reports/verified/activations.csv).

**Regular coverage, A vs C.** The service order was A B C X X C B A. Each start ran three warmed, unprofiled HTTP windows per workload. Cells below show the change between service medians in the first and reverse orders. C and A completed 2,688 requests across 144 windows. With these FULL buckets I measured the first three commits. I did not run a second regular-coverage matrix on J.

| Workload | Output tok/s change | Latency change |
|---|---:|---|
| C1 128/128 | +15.62% / +27.04% | TPOT p95 −19.23% / −21.66% |
| Mixed C8 | +11.76% / +7.61% | TPOT p95 +22.75% / −21.29% |
| Variable C8 | +2.34% / +5.30% | ITL p95 −10.65% / −13.93% |
| Dynamic C128 | −0.05% / +4.36% | TTFT p50 −11.03% / −9.39%, ITL p95 +1.47% / +14.46% |

[All 12 workloads and both orders](h100/readback/reports/main-summary/medians.csv) · [Raw windows](h100/readback/reports/formal/windows.csv) · [Resources](h100/post/resources.csv) · [HTTP streams and server logs](h100/http-h100.tgz)

**Limited coverage, C vs J.** I set FULL sizes to `[1, 2, 4]` for both versions and kept PIECEWISE sizes starting at 8 and 16. C fell back to eager, J used the next shared PIECEWISE size. Both orders ran on the same cards, C J J C. All 444 requests finished. [All 222 paired outputs matched](h100/readback/reports/gap-summary/output-check.csv). Both ranks recorded 235 PIECEWISE dispatches at the target width on each 5, 8 and 12-row diagnostic, replacing 235 eager dispatches each on C. No new captures were needed.

![TP2 decode when FULL is capped at four requests](h100/full-miss-en.png)

Keep FULL coverage at common widths. At eight rows J delivered 46–47% of C with regular FULL coverage in a separate run. TTFT p50 moved in both directions, +29.0% / −0.9% at five rows and +32.6% / −19.4% on Mixed C8. Two runtime JIT warnings occurred in one reverse-order C Mixed C8 window. I kept it in the comparison.

[All five comparisons](h100/readback/reports/gap-summary/medians.csv) · [Graph counters by rank](h100/readback/reports/full/routes.csv) · [All windows including controls](h100/readback/reports/full/windows.csv) · [JIT events](h100/readback/reports/telemetry/runtime-jit.csv) · [Resources](h100/post-gap/resources.csv) · [Both GPUs and both orders](h100/full-miss.csv)

## Why single-request decode changed

For a warmed 128/128 request, A and C each scheduled 640 passes. The engine issued 1,280 vs 640 worker RPCs. On C each rank reused the prepared inputs on 381 of 381 decode Core passes. Input and attention preparation calls per rank fell from 1,280 to 518.

![Warmed C1 CPU, runtime and GPU timelines on a common scale](h100/readback/reports/profiles/c1-A-vs-c1-C.png)

In these separate ops traces decode took 1,224.89 vs 929.68 ms. The p95 difference between the ranks starting the same host graph launch fell from 2.71 to 1.45 ms. The two GPUs were simultaneously idle for 56.00 vs 58.47 ms. The shorter collective intervals and closer launch times are consistent with less waiting for a peer. CPU and GPU work overlap, so I do not add these intervals to estimate wall time.

[Phase metrics](h100/readback/reports/profiles/c1-A-vs-c1-C.csv) · [Collective intervals](h100/readback/reports/collectives/collectives.csv) · [Raw two-rank traces](traces/out) · [Other paired traces](h100/readback/reports/profiles) · [State checks](h100/readback/reports/verified/proof-comparison.csv)

## Output checks and limits

- All 57 A/C differences among 1,344 paired requests occurred on Dynamic C128. Across restarts A differed on 32/384 C128 requests and C on 24/384. With the order fixed and batch histories aligned, A and C agreed on 1,152/1,152 pairs. The free-arrival differences are retained. [First differing token](h100/readback/reports/main-summary/first-forks.csv) · [Restarts](h100/post/repeat-pairs.csv) · [Queue controls](h100/supplemental/reports/consistency.csv) · [Geometry and state](h100/trajectory/audit-A-vs-audit-C/totals.csv)
- The separate rank 1 injection used X, which shares the fused worker code. The worker raised `SystemExit` and the service exited in 14.51 seconds. The shutdown record lists no remaining GPU processes. The logs include host shared-memory cleanup warnings and unavailable optional transports. [Fault](h100/readback/out/fault-X/fail-stop.json) · [Worker exit](h100/readback/reports/verified/system-exit-1.json) · [Shutdown](h100/readback/out/fault-X/shutdown.json) · [All attempts](h100/readback/reports/attempts/all-attempts.csv)
- The H100 archive has 348 formal windows and 5,820 completed requests across all variants. The RTX 3080 archive has 744 formal windows and 6,120 completed requests. No formal request failed. Eight H100 responses with grouped token arrivals were excluded from ITL. [H100 counts](h100/readback/reports/http/verified.json) · [3080 counts](3080/http/verified.json) · [Final CPU checks](cpu/validation.log)

## Exploratory controls

On four RTX 3080 cards I compared two separate TP2 pairs in reverse orders. The 624-window main screen included P (prefill only), M (mixed only), D (both), K (avoid unnecessary reordering) and X (also reuse installed positions across a chunk boundary). Each pair then ran the 5-workload reduced FULL grid with C and a preliminary E variant, and separately with C and J. L and R used different physical GPUs. [Main screen](3080/main/compare/medians.csv) · [Earlier control](3080/miss/chk/medians.csv) · [C vs J](3080/missnew/compare/medians.csv) · [Raw HTTP and logs](3080/http-3080.tgz)

X reused 34 of 36 Core inputs with 512 prefill tokens and one active decode token. Both ranks used PIECEWISE 520. On the other two Core 0 passes, the decode row joined after Prelude. The 640-token diagnostic is separate from the 512-token timings. In the latter, X improved incoming 512-token TTFT with one active decode, but the active request's ITL p95 increased, isolated 512-token TTFT rose by 3.25% / 3.48% and Dynamic C128 TTFT p50 rose by 9.13% / 10.62%. The extension remains outside this PR. [513-token audit](experimental/width-513.csv) · [C vs X](h100/readback/reports/main-summary/medians.csv) · [Matched state checks](h100/trajectory/audit-C-vs-audit-X/totals.csv) · [Time to early tokens](experimental/medians.csv)
