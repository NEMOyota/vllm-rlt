# H100 TP2 data index

[Wiki](../../README.md) · [Methods](../../METHODS.md) · [Joint tables](../../JOINT.md) · [Retest tables](../../RETEST.md) · [Scheduling](../../FAIRNESS.md) · [Limitations](../../LIMITATIONS.md)

Study 01 is `joint`. Study 02 is `pair`. A service is uniquely identified by run, phase and arm. Add workload and zero-based repetition for a window. The same service ran three measured windows for each workload after warmup. The two studies share [the request manifest](../tp2/requests.csv).

| Dataset | Contents |
|---|---|
| [Study 01](../tp2/windows.csv) / [Study 02](../retest/windows.csv) | 489 and 204 measured windows. All 693 are retained, including all order and arrival effects. |
| [Attainment](attainment.csv) | 6,966 observations with three raw values, median, native service, native value, attainment score and improvement. Rows require eligible measurements in all three windows. |
| [Below 95%](below-95.csv) | Filtered view of any score below the reference, including context-only comparisons. |
| [Scope](scope.csv) | Reference count, denominator and minimum for five metrics on the eight serving loads where available. Historical references carry no new qualification verdict. |
| [Coverage](coverage.csv) | Totals by service and workload across three windows. Includes failed requests, ITL eligibility and early-token coverage. |
| [Scheduling](scheduling.csv) | Matched G1/F, G2/G1, G2/F, G3/G2 and G3/F results where available. The win count pairs windows by repetition. |
| [Client timings](queue-timings.csv) | 2,532 arrival and Mixed C8 records. Times in ms. Start is relative to the earliest submission within that window. Lag uses the scheduled arrival where defined. The client order is one-based. Local request ordinals are zero-based. |
| [Resources](resources.csv) | Service startup time, KV, graph inventory, preemption counter delta, per-device memory at readiness and after the run, and GPU utilization weighted by available sample counts. Time in seconds, memory in MiB. Native graph count is unreported. |
| [Arrival order](../retest/arrival-order.csv) / [eligible pairs](../retest/early-common.csv) | Retest client-order checks on selected cases and reanalysis of the same eligible requests on both arms. |
| [Early gaps, joint](../tp2/early.csv) / [retest](../retest/early.csv) | Counts over 250 ms, maxima and percentiles by prompt class. |
| [GPU samples, joint](../tp2/gpu-windows.csv) / [retest](../retest/gpu-windows.csv) | Per-window sample counts, utilization, memory use, power, temperature and clock frequency. |

## Reading the fields

- `output_tps` and `completed_rps` use output tokens and completed requests per second. The wall interval includes the entire arrival trace.
- `ttft`, `tpot`, `itl` and `e2e` use milliseconds. The overall metrics have P50, P95 and P99. Each short/long cohort reports TTFT and E2E P50/P95, TPOT and ITL P95, and the early series at P50/P95.
- `firstgap95` spans tokens 1 to 2. `early95` spans tokens 1 to 8. `t895` spans submission to token 8. Suffixes 50 and 95 denote window percentiles. These fields require at least eight tokens and unmerged token events. Short prompts have at most 256 tokens.
- `native_pct` uses 100 × candidate / native for rates and 100 × native / candidate for latency. `improvement_pct` uses percent increase in rate or percent decrease in time relative to the named control. Both favor larger values. Only five primary measures in the main serving set carry a threshold interpretation. Missing observations stay blank.
- `native_phase` identifies A from Study 01. Its main and tight services provide historical context in Study 02. The two studies are never combined to create a paired win.

Use the [public verifier and reconstruction commands](../../METHODS.md#reproduction) to rebuild the comparison tables.
