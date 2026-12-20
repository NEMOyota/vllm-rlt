# Matched TP2 follow-up · Measurement protocol

[Results](README.md) · [Control definitions](METHODS.md) · [Software and hardware](runtime.md) · [Service arguments](repro/launches.json) · [Archive digests](repro/archives.csv)

## Recheck the published numbers

Run `python3 -B reports/verify.py` from the root of this branch. It reads the published CSVs, recomputes per-service medians and W scores, and checks the 108 formal service windows, 36 warmups, 126 W windows and 48 profile index entries. This validation needs only the Python standard library. It does not replay the model.

## Match the service configuration

Use the commits, executable and arguments in [the launch log](repro/launches.json). Each `main-` row specifies an uninstrumented server. Use its own revision and the matching model, vLLM and package versions in [Methods](METHODS.md) and [Runtime](runtime.md). Local paths and loopback ports depend on the host.

1. Start B, C, D, E0 and E in that order, one at a time, with both GPUs available. After the separate diagnostics the original study completed D0, the automatic executor arm. Its first attempt had stopped before warmup because the logger hid the startup message. For D0, omit the executor argument and enable INFO for `vllm_rlt.entrypoints.auto_executor`. Verify `Using LoopMultiprocExecutor for async Inkling TP (native output rank)`.
2. Match each input with `arm`, `workload`, `rep` and `input_sha` in [windows.csv](tables/windows.csv). Each service uses the six workloads in [the workload table](METHODS.md#workload-and-accounting). Run the warmup (`rep=-1`) separately, then the three measured windows. Keep TTFT, TPOT and ITL in milliseconds and output rate in tokens/s. Take the median of each window metric across repetitions 0, 1 and 2.
3. On separate `audit-` services, warm the first prompt of each serial test eight times. Collect the two trace modes separately, on both ranks. Use the explicit loop executor for the D0 diagnostic because the diagnostic hooks change eligibility. Keep the timing data from the ordinary server. Compare the real execution paths to [these observed counts](tables/paths.csv).
4. Review [the original verification summary](repro/verification.json), [timing coverage](tables/timeline.csv) and [source index](tables/sources.csv). The aligned trace excerpts in [the profile index](README.md) cover the transition from final prefill through the first decode Core. The original full traces, client payloads and the exact follow-up runner remain in the source archives. This page supplies launch settings and a numerical audit. The [separate W1–W7 reproduction kit](../tools/pr4/README.md) includes the runner for that study.

One service per arm means startup cache state and run order can matter. Keep warmups out of all performance comparisons.
