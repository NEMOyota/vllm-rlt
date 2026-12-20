# Matched TP2 measurements for #257, #292 and #293

This supplement uses the submitted heads in the table below and the frozen prompts from the original TP2 study. All comparisons are within this supplement. The [original native reference](https://github.com/NEMOyota/vllm-rlt/blob/170f470e48c4dc6137d6244ade7e9c31d7124d58/METHODS.md) and the [14-case combined qualification](https://github.com/NEMOyota/vllm-rlt/blob/052e3c1c8303b39f3ae0f6d31005b27221072575/QUALIFICATION.md#fixed-depth-results) used different service starts.

## What each comparison tests

| Label | Code | Executor in speed tests | Extra FULL prefill | Compare against |
|---|---|---|---|---|
| B | [Plugin2 7a4070d](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411) | Native MP | None | Frozen parent of #257 |
| C | [#257 15e8560](https://github.com/NEMOyota/vllm-rlt/commit/15e856083a5952c9cbca0e66646557e9f2a2dfec) | Native MP | None | B for graph padding |
| D0 | [#292 bf81f8d](https://github.com/NEMOyota/vllm-rlt/commit/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d) | Backend omitted, automatic loop executor | None | C for the combined effect of serialization, RPC dispatch and Core reuse |
| D | Same #292 | Explicit striped loop executor | None | D0 for reply rotation, C for the whole opt-in configuration |
| E0 | [#293 a3aff04](https://github.com/NEMOyota/vllm-rlt/commit/a3aff04c0f014d27bcb3509d56668ef00cba6bfe) | Native MP | None | C for the new registrations and any incidental cost of this head with capacities omitted |
| E | Same #293 | Native MP | Five capacities | E0 for adding capacity-based routing, C for the combined effect |

#292 and #293 each build directly on #257. All six arms use the original scheduler, without #294. All six use the same native JIT setting. E0 includes the new registration logic without adding prefill FULL capacity. It does not disable native JIT in the control. Giving E the capacity list alone activates automatic routing. Native MP means vLLM's multiprocessing executor running the RLT plugin. The native model baseline was **not** re-run on this instance.

## Workload and accounting

Two H100 SXM 80 GB GPUs with NVLink. TP2, [vLLM 6b013f5](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49), Inkling-2 Mini VarLoop `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`, three Core passes, independent KV, asynchronous depth 2, 512-token chunk limit, 4,608 maximum sequence length, 128 maximum sequences, static 3,072 blocks, no prefix caching. Greedy streaming generation, EOS ignored. We used the checkpoint's `inkling2` quantization, BF16 compute setting and automatic KV dtype. See [actual parameter and cache types](tables/types.csv). This measures the deployed checkpoint. It cannot establish a dense BF16-only weight or accumulation result.

| Test | Inputs / outputs | Client control | Requests per measured window |
|---|---|---|---:|
| W1 | 128 / 128 | Serial, closed loop | 8 |
| V8 | 55–220 / 16 | Closed loop, concurrency 8 | 32 |
| W3 | 4,096 / 128 | Serial, reduced request count | 4 |
| Decode | 1,024 / 512 | Serial, W5 lengths only | 3 |
| Mixed-C8 | 32–4,096 / 8–128 | Simultaneous release | 8 |
| Dynamic-C128 | 16–40 / 8–32 | Simultaneous release | 128 |

The workload labels follow the TP2 manifest. Only W1 matches the RFC shape, concurrency and count here. Neither the synthetic TTFT probes nor a new W1–W7 qualification are part of this supplement. We verified the 96 original input hashes and all common metrics in the six selected workloads on B/C/D/E, including the warmups, before allocating a GPU.

Each service warmed the closed-loop tests with one request per concurrency slot and the barrier tests with a full wave. The six tests then ran in the table order for three rounds. The medians use all three per-window values. A percentile in the report is the median of the window percentiles. Windows from one process share state. A percentage delta is 100 × (after / before − 1). Negative latency changes are favorable. The host, runtime, disk caches and model were shared. This was one launch per measured arm without alternating order. Small differences are descriptive. The first service also paid initial compilation costs. Do not use its readiness gap to claim a startup improvement.

Output rate uses completed tokens divided by wall time from first client request to final response. TTFT ends at the first observed nonempty token event. TPOT divides the time from first to last token by output count minus one. E2E ends on stream completion. ITL pools observed inter-event intervals only for streams with one token per nonempty event. No interval is subdivided or imputed. All requests stay in the reported totals. The comparison of generated token IDs pairs the same workload, round and prompt index across services. It cannot resolve numerical causality, task accuracy or RNG equivalence.

## Evidence boundaries

- The uninstrumented services had no scheduler subclass, worker extension or profiler. The original D0 startup guard required an INFO line from `vllm_rlt.entrypoints.auto_executor`. The default log configuration only targets the `vllm` namespace. The first attempt stopped before warmup or timing. Its records are retained. The D0 catch-up adds that logger only and leaves the executor argument absent. The validation script confirms the selection message.
- Diagnostic services use the same frozen sources, prompts and limits. Their scheduler and worker hooks disqualify implicit executor selection. The D0 diagnostic therefore explicitly selects the same ordinary loop executor. The D diagnostic uses the striped executor. This tests the execution path separately from selection. Observer annotations keep the inherited `pr4/` prefix for the original parser. No #294 scheduler is installed.
- Each capture uses the first fixed prompt from its matching test, warmed eight times. Each service runs W1 then W3. For each, a low-overhead trace and a second trace with shapes, Python stacks and memory events cover the complete request. Full-mode instrumentation alters timings. The figures use the lighter mode exclusively. The longer 1,024/512 decode control and C8/C128 throughput windows have no matched full CPU/GPU profiles. V8 and Mixed-C8 use additional untimed path diagnostics. They replay the request manifest, not a locked schedule.
- A worker group counts once after checking rank agreement. The graph manager's actual return determines replay. A prepared size alone never counts as a hit. A path with no graph call or with eager fallback is listed separately. Graph API launches can outnumber logical passes under PIECEWISE. Core reuse counts the runner's actual fast path.
- The request view aligns at HTTP send. The zoom aligns at scheduler consumption of the final prefill sampling reply. This marks host consumption, not queue arrival. CPU and GPU timestamps use the trace clock and per-rank worker markers. Runtime correlation IDs associate kernel launches with worker ranges. [Mapping coverage](tables/timeline.csv) and [rank-specific costs](tables/phase.csv) make unlinked work explicit.
- Device span runs from the first to the last associated operation. Activity is the union of associated kernels, copies and fills. Uncovered time is the complement inside the span. It can include other work outside the annotation and cannot establish hardware idleness. Host sync measures the union of observed CUDA synchronization calls. CPU and GPU ranges overlap. They must not be added. Prefill and decode are classified by the dispatched pass. The phase split for host synchronization uses the first sampling receipt.
- The [trace index](tables/sources.csv) maps exported files to the full gzip traces and SHA-256 digests. The four `*-all.json.gz` files open in Perfetto or a Chrome trace viewer. They show both ranks in all six services around the first sampling reply, placed at 100,000 µs on the common axis. The scheduler and MP tracks are process-wide. Each excerpt spans the final prefill Coda, first decode Prelude and first decode Core 0. The complete profiles stay in the original archive.
- Registry key counts and application log warnings describe distinct observations. A second-resolution warning that overlaps a window edge is marked as a boundary case. A missing warning does not prove absence of compilation. A graph inventory is a startup fact, independent of measured replay counts.

AI assistance was used to adapt the experiment, analyze results and draft this material.
