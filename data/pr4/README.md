# Study 03 data guide

[Results](../../QUALIFICATION.md) · [Standalone controls](../../PR4-LOCAL.md) · [Reproduction](../../tools/pr4/README.md) · [Offline dashboard](../../charts/pr4/study-03.html)

## Choose a comparison

| Question | Read | Reference |
|---|---|---|
| Does the stack reach native performance in every fixed-depth case? | [All 140 checks](rfc236.csv) · [Misses and open checks](below-95.csv) · [Pass counts](gates.json) | A, native vLLM, measured in this study |
| Why did token two arrive sooner at concurrency one? | [First Decode profiles](../../PR4-PROFILING.md) · [Separate timing and trace files](c1/README.md) | F → G2 with one active request, outside the 330-window matrix |
| What does #294 add to the three TP changes? | [Per-metric comparisons](contrasts.csv) | F → G2 for the cumulative scheduling effect |
| Which part of #294 changes the result? | [Medians](medians.csv) · [All measured windows](windows.csv) | F → G1 for first Decode lookahead, G1 → G2 for running-first, G2 → G3 for optional sharing |
| Does the standalone change help without the TP stack? | [Standalone comparison](local/sm86-speed-contrast.csv) · [All 60 windows](local/sm86-speed.csv) | Unmodified Plugin2, on two pairs of RTX 3080s with a device swap |
| Does the backlog result repeat? | [Independent services and earlier studies](retests.csv) · [Wait opportunities](opportunities.csv) | Compare F, G1, G2 and G3 within each order and block budget |
| Does the model produce identical outputs? | [Summary](output-summary.csv) · [Pairs](pairs.csv) · [Mismatches](differences.csv) · [Within-service](repeatability.csv) · [Across services](paired-stability.csv) · [Three-arm agreement](three-arm-repeatability.csv) · [Repeatable F/G2 differences](repeat-differences.csv) | W tests compare text and length. Custom tests compare token IDs. |
| What is the sampling coverage? | [Request-level observations](request-timings.csv) · [Window device samples](window-devices.csv) · [Service samples](devices.csv) | Use the window key to join rows. GPU totals are per device. |
| Which scheduling decisions actually happened? | [Audit summaries](efficiency.csv) · [Stage counts and padding](stage-counts.csv) · [Releases](releases.csv) · [Waits](wait-requests.csv) | Eight instrumented service starts, separate from all timed windows |
| How can I verify a median? | [Verifier output](verification.json) · [Timing cross-check](timing-crosscheck.csv) · [Recompute from raw files](../../tools/pr4/offline_check.py) · [Score from CSVs](../../tools/pr4/aggregate.py) | Includes prompt identity, output lengths, warmup exclusion and service checks |

### Scope of each row

- Each formal window has the key `phase, arm, workload, rep`. Repetitions are zero-based in the files. Every reported median uses three formal windows from one service. Each contrast compares two medians. `round1` to `round3` are ratios for corresponding individual rounds. They are descriptive, with no independence assumption.
- `main` uses 3,072 KV blocks. Only A, F and G2 run W1–W7. Only F, G1, G2 and G3 run the three C8 loads and six fairness cases. `tight` and `reverse` use 1,536 blocks. The reverse order is G3, G2, G1, F on fresh services and covers only backlog and active Decode.
- The [W inputs](../../tools/pr4/plans/community-inputs.json) freeze the sampled order. Each W window uses eight warmup requests with the pinned vLLM client, seed 0 and temperature 0. W1–W5 ignore EOS and require the specified length. W6 and W7 allow EOS, cap output at 512 and use the same new public [ShareGPT freeze](../../tools/pr4/inputs/ShareGPT-W67-Inkling/provenance.json). The historical community file was unavailable.
- The [custom manifests](../../tools/pr4/h100/waves.json.gz) specify tokens, seeds, output budgets and, where applicable, the arrival clock. Each custom scenario gets one untimed warmup window per service. The client uses a fixed output budget. Closed-loop tests replenish requests up to the concurrency limit. The barrier test releases all participants together. Arrival tests schedule requests relative to one start time. `offset_lag_p95_ms` measures client release lag.
- The W protocol and the short C8 protocol have different output budgets and clients. The two sets of ITL values should not be pooled. Raw text, public-corpus contents and private server logs are excluded from this repository.

### Workloads outside W1–W7

| ID | Arrival pattern | Request count per window | Inputs and output budgets in tokens |
|---|---|---:|---|
| CB8 | Eight concurrent, closed loop | 32 | 128/16 |
| V8 | Eight concurrent, closed loop | 32 | 55–220/16 across eight lengths |
| Mixed-C8 | Barrier | 8 | 32–4,096/8–128 |
| one-long | One long followed by six short within 32 ms | 7 | 4,096/16 and 128/16 |
| arrivals | Four long, three staggered short arrivals by 2,450 ms | 7 | 4,096/24 and 128/16 |
| pressure | Eleven long followed by five short at 4 ms intervals | 16 | 4,096/16 and 128/16 |
| refill-long | Ten long with five short, last arrival at 1,125 ms | 15 | 4,096/32 and 128/24 |
| refill-short | Two long with twelve short, last arrival at 850 ms | 14 | 2,048–4,096/32–48 and 64–128/16 |
| active | Two short, then five long starting at 80 ms | 7 | 128/64 and 4,096/16 |

### Repeatability

[Output context](output-context.csv) reports counts. Divide a comparison count by `pairs` in the same row to obtain its rate. The first four rows are overlapping summaries, followed by seven workload totals and 14 individual cases. Do not add subtotals to the case rows.

- `A_within`, `F_within` and `G2_within` sum the three pairwise comparisons between rounds on one service. `A_F`, `A_G2` and `F_G2` compare the same round across services.
- `both_stable` and `stable_different` count positions. `variable_pairs` counts F/G2 mismatched pairs at positions where at least one of those two services varied. Each stable disagreement accounts for three mismatched pairs.
- [Prefix counts](output-prefixes.csv) contain one row per F/G2 mismatch, keyed by workload, zero-based round and request index. `median_prefix_chars` is conditional on unequal text. `different_by_N_chars` counts pairs whose text differs within the first N Unicode code points, with all pairs as the rate denominator. A missing median means no text differed.
- [Concurrency comparisons](same-input-concurrency.csv) use two different configurations on one service. Their ordered inputs, output cap and EOS setting match. Columns `round1` through `round3` count different text or lengths in corresponding rounds. The workload ID gives the concurrency in `c` and total requests in `n`.

One position is one workload and request index across three rounds. The two ShareGPT sizes overlap, so positions are not distinct underlying prompts. We count a build as repeatable at that position only when all three output texts and lengths match exactly. In the three-arm table, `all_equal` and `all_distinct` compare the three repeatable builds. `A_F`, `A_G2` and `F_G2` count exclusive matches of that pair. We keep positions with any variation in the [overall comparison](output-summary.csv).

For repeatable F/G2 disagreements, the request index starts at zero within the workload. `common_prefix_characters` counts identical leading Unicode code points. A shared character prefix cannot locate the first token or logit difference. The digests cover UTF-8 text. No generated text is distributed in this table.

### Metric definitions

Each W case has five checks per candidate. The throughput score is candidate output tokens/s divided by native output tokens/s. Latency scores use native divided by candidate for TTFT and TPOT at P50 and P95. A score of 0.95 passes. The calculation uses unrounded medians. A failed request, an invalid length or an unavailable denominator blocks the affected comparison. The printed rate change and latency change use the plain candidate-to-reference percentage difference. In that column, a negative latency change is good.

TTFT measures the first output seen by the client. TPOT uses the post-first-token duration divided by the number of remaining tokens. The native W client uses its final response latency, the custom client uses the timestamp of the last output event. E2E includes the whole request. W ITL is the native client’s event series. `itl_count_mismatch` counts requests whose number of reported intervals differs from the number of output tokens minus one. It does not identify the source of buffering. The custom client excludes a request from ITL and early-token timing when any event has more than one token. TTFT, TPOT, completion rate, E2E and throughput still include that request.

In the custom tables, short means at most 256 input tokens. Each cohort has TTFT, TPOT, E2E and ITL in ms. `firstgap95` is the P95 first-to-second-token interval. `t895` measures P95 from submission to token eight and `early95` measures P95 from token one to token eight. Their P50 and P99 equivalents use the same eligible requests. An empty cell indicates unavailable evidence.

### Mechanism and resource diagnostics

- [Raw audit counters](observations.csv) distinguish scheduler dispatches from forwards per rank. [Stage counts](stage-counts.csv) group each by operation and by pure Prefill, mixed or pure Decode. The effective Core width is useful spans divided by nonempty Core dispatches in that population. Forwards have their own useful rows and physical token counts. Their difference in token positions measures padding. Direct Core replay is included. Neither physical counts nor logical counts are doubled for TP2.
- [Admission records](opportunities.csv) and [cohort summaries](cohort-waits.csv) start when the request enters the scheduler. A resource check considers free slots and the pages needed for the next chunk at entry. A request that fits in this snapshot can still lose capacity to earlier work in the same batch, be on the wrong operation or wait for an older arrival. These are observations of actual scheduling, with no counterfactual replay. Preempted requests are counted separately from first admission. The observer and client use the same monotonic clock. TTFT in this diagnostic can be split per request into time before arrival at the scheduler, first admission wait and time from admission until the first output at the client. Quantiles of the parts do not add to the quantile of the total. Counts of mixed early Core spans cover Decode positions producing tokens two through eight. They count logical Core spans, including any retries. Observer timings are diagnostic only.
- [Engine metrics](metrics-deltas.csv) are differences between Prometheus snapshots. They can include warmups and the engine may publish them late. Use the explicit scheduler events for the diagnosis of a specific scenario.
- [Resource records](resources.csv) contain the block setting, reported token capacity, graph count and startup time. Native capture counts and plugin entries have different granularity. GPU utilization and memory use are sampled once per second and restricted to timed request intervals for the performance services. A brief peak may be missed. Graph capture and runtime compilation messages come from each whole service log.
- The [single-request trace summary](profile-traces.csv) covers one 128/8 G2 request on an instrumented service. Kernel durations may overlap. The interval union counts overlapped time once per trace and device. Gaps in observed kernels may include transfers, runtime work or profiler overhead. Name categories are a diagnostic grouping and cannot prove a particular transport path or communication bottleneck.
