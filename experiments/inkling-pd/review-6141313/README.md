# Inkling PD review evidence for #261

The standalone PR is [`6141313`](https://github.com/NEMOyota/vllm-rlt/commit/61413135f02fe2582531d206de0d5a6dc33f8d24). I tested it on CPU and four RTX 3080s. **The H100 data below comes from a temporary integration, `a2cc090`.** It adds the #293 runtime at `086e0b0` and PD warmup, with `rlt_first_prelude_graph=true` on RLT D. The PR defaults to an eager first Prelude. I still owe a standalone H100 comparison and a first-divergence replay at identical batch geometry and token history.

[Review by thread](261-REVIEW.md) · [How to verify](REPRODUCE.md) · [Build identities](build/heads.txt) · [Source and published digests](files.csv) · [Checksums](SHA256SUMS)

## Standalone checks

| Check | Result | Records |
|---|---|---|
| CPU suite | 1,099 passed, 231 skipped | [pytest](checks/cpu.log) · [lint](checks/lint.log) · [CLI and docs](checks/docs.log) · [mypy](checks/mypy.log) |
| PD subset | 163 scheduler and transfer tests, 79 decode graph tests, 11 first Prelude tests | [253 passed](checks/pd.log) · [node IDs](checks/pd-collected.log) |
| Graph and scheduler subset | 440 passed | [pytest](checks/graph.log) |
| Extra CPU stress | 272 page layouts and lengths, 240 one-slot cases | [512 passed](checks/sweep.log) · [page sweep](checks/test_page_sweep.py) · [slot pressure](checks/test_pressure_sweep.py) |
| Four RTX 3080s, two ranks per role | 833 paired sequences and 300 sampled logits hashes matched across the two builds using host-backed transfer | [GPU and ranks](rtx3080/devices.jsonl) · [two runs](rtx3080/paired/summary.csv) · [hashes](rtx3080/paired/logit-hashes.json) · [differences](rtx3080/paired/differences.json) |

The subsets overlap the full suite. The extra sweeps run outside it. The 3080 fixture compares the two builds on the same input plans. It does not exercise NIXL on device memory. See the [standalone P log](rtx3080/fwd-base/P.log), [standalone D log](rtx3080/fwd-base/D.log) and [integration driver](rtx3080/fwd-jit/driver.log).

## Two H100s, integration only

I measured **S** (native vLLM 1P1D), **F** (RLT 1P1D) and **H** (two colocated RLT replicas) with TP1 per engine, three passes and the same global concurrency. Both RLT deployments used the integration. The seven representative W1–W7 cases have three windows per deployment. All 3,024 requests finished. Compared with S, F met the 95% screen on 7/7 throughput, 14/14 TPOT and 5/14 TTFT medians. Only W3 and W4 met all five targets. H had higher throughput in every case.

[Window plan](h100/plan.csv) · [Environment](h100/environment.json) · [Launch settings](h100/launches.json) · [63 windows](h100/summary/windows.csv) · [3,024 requests](h100/summary/requests.csv) · [Medians](h100/summary/cells.csv) · [Ratios](h100/summary/comparison.csv) · [Resources](h100/summary/resources.csv) · [Verification](h100/summary/verification.json)

![Integrated RLT and native vLLM PD, seven workloads](h100/figures/F-vs-S-en.png)

On W4, splitting RLT across P and D reduced TPOT p95 from 38.96 to 11.00 ms. It also raised TTFT p95 from 4.51 to 7.94 s and reduced throughput from 697.83 to 445.76 tok/s. Of 192 paired streams, 155 had a distinct event for each token on both deployments. After the second token, 139 of those replica streams had a gap above 50 ms, compared with zero on PD. Among the 114 pairs with matching IDs, the counts were 101 and zero. The plot below uses the paired subset for gaps. The headline table uses the full eligible population for each arm.

![W4 paired token gaps](h100/figures/w4-continuity-en.png)

[Paired populations](h100/independent/w4-populations.csv) · [Token intervals](h100/independent/w4-intervals.csv) · [Colocated comparison](h100/figures/F-vs-H-en.png) · [Producer HTTP timing](h100/independent/timing-scope.csv)

## Diagnostics separate from timing

- [Graph dispatch](h100/diagnostics/graph-routes.csv) and [role totals](h100/diagnostics/audit.csv) show 122 P and 431 D graph hits for F, including 14 Prelude, 45 Core and 15 Coda hits at 5 live rows and width 8.
- [W5](h100/diagnostics/w5.json) completed all 64 requests with the external client. The [cancellation ledger](h100/diagnostics/cancellation.csv) retains the observer error, the missed 3,072-token HTTP overlap, the 4,096-token HTTP overlap and the scheduler and TCP controls. [Transport](h100/diagnostics/transport.csv) · [Handle lifetimes](h100/diagnostics/nixl-handles.csv).
- [Output pairs](h100/independent/outputs.csv) include self-comparisons. I kept [stable differences](h100/independent/stable.csv), [isolated logits](h100/diagnostics/logits.csv) and [concurrent replay geometry](h100/cohort/cohort.csv) separate. None of the three historical pairs reproduced at matching geometry in the concurrent runs.
- [Ops-only timeline](h100/figures/S-F-match128-ops.png) · [Detailed timeline](h100/figures/S-F-match128-full.png) · [Long prompt](h100/figures/S-F-match4096-ops.png) · [Phase totals](h100/figures/profile-windows.csv) · [Trace checks](h100/figures/trace-validation.json). All four profiles used eight output tokens per request. The public copy includes trace summaries and annotated plots.

## W4 compilation and shutdown

The only formal JIT warning on F came from P at [14:05:56 UTC](h100/raw/F/P.log#L904) in [round 1](h100/summary/windows.csv). The [startup key](h100/triton-keys.jsonl#L64) specializes `stride_lse_h` for divisibility by 16. The [runtime key](h100/triton-keys.jsonl#L105) lacks that specialization. The recorded zero means no divisibility annotation. The LSE pointer stayed aligned. [Key match](h100/jit-specializations.csv) records a cache-file time offset, not the duration of the stall.

| F W4 | tok/s | TTFT p95 ms | TPOT p95 ms | ITL p95 ms | E2E p95 ms |
|---|---:|---:|---:|---:|---:|
| Round 1, JIT | 438.94 | 8,143.56 | 11.56 | 19.69 | 9,605.61 |
| Round 2 | 446.33 | **7,941.75** | 10.83 | 12.60 | 9,257.67 |
| Round 3 | **445.76** | 7,933.54 | **11.00** | **13.41** | **9,289.18** |

I retained all three rounds. Bold cells supply the headline medians. The single warning does not measure how much faster round 1 would have been with that key precompiled.

At [shutdown](h100/final-gpu.txt#L27-L32), both GPUs showed 0 MiB and no compute process. The final host check counted one regular file in `/dev/shm`. It recorded no baseline listing, name, creator or inode. Python [resource tracker warnings](h100/shutdown.csv) occurred on S, F and H. Those are counts at process exit, before the tracker tries to unlink objects. The [archive scan](h100/host-inventory.json) covered 705 text files including 51 logs, plus 20 compressed traces. It found no identifier linking a warning to the final file. I cannot establish its origin or rule a host leak in or out. The next standalone run should record file metadata before startup and after each deployment stops.
