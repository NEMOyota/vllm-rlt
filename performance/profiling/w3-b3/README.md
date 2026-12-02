# Four W3 profiles on one Ascend 910B3

Use an initialized Phase 2 container. By default, the launcher runs four independent Python processes serially on the same card. The first pair uses Ops-only. The second uses Full. A loads upstream `4821d47` with caching off. D loads final PR `145e71f` and primes its cache with 3,072 tokens. Workload generation, warmup, engine creation and sampling come from `adbb3c3`. Git creates detached checkouts under the result directory.

```bash
export MODEL=/path/to/Ouro-1.4B
export OUT=/workspace/w3-b3-profiles-01
export CARD=2 CPUS=48-71
bash performance/profiling/w3-b3/run.sh
```

Card 2 and CPUs 48–71 match the archived B3 W3 runs. Use the same assigned card and allowed CPU set for all arms. Pick a result directory on a volume with space for four large raw/exported traces and a temporary device-interval index. Full traces with 128 output tokens can be much larger than a TTFT capture. Git and the original CANN/PyTorch/torch_npu environment are required. Analysis uses the Python standard library. Full uses CPU/NPU activity, shapes, memory and stacks. Ops-only uses the same activities with all three flags disabled. Each target keeps the 128-token output budget and its reserved KV pool.

The whole-request scope starts at target submission and ends after the final stream synchronization. Both arms run the original full warmup first. D also completes a zero-hit primer. The launcher checks the weight and config hashes, device identity, input digest, actual hits, scheduled chunk spans, SDPA/FIA counts and all 128 generated IDs, exit depths and finish reason against the archived B3 worker. A should compute 4,096 rows in sixteen chunks. D should compute 1,024 rows in four. A numerical mismatch retains the output under `private/` and stops the run.

## Two-card capture

In the same container, use a fresh output directory and pass `--parallel`. Ops-only uses card 2 (CPUs 48–71) and Full uses card 3 (CPUs 72–95) by default. If other resources were assigned, set all four variables explicitly. The launcher checks that the physical cards differ and that the effective CPU sets are disjoint.

```bash
export MODEL=/path/to/Ouro-1.4B OUT=/workspace/w3-b3-parallel-01
export OPS_CARD=2 OPS_CPUS=48-71 FULL_CARD=3 FULL_CPUS=72-95
bash performance/profiling/w3-b3/run.sh --parallel
```

The first wave collects upstream OFF on both cards. Once both finish, the launcher exports and analyzes their profiles one at a time. The second wave repeats this for final PR primed HIT. Each mode has one same-card A/D pair and the normal run still collects four targets. An export failure limits the matched short-window fallback to the affected mode. The two cards share host memory and storage. Use within-mode A/D comparisons for attribution. The unprofiled Phase 2 records supply the speed measurements. One `public/` directory contains both pairs.

## Exports and recovery

Each completed request is saved before offline export. The launcher uses the offline analysis entry point in torch_npu 2.9.0.post2. If a whole-window export or event analysis fails, it keeps that attempt and tries a matched short pair in the affected mode. Each short capture covers the last 256-token prefill chunk through the second visible token and a boundary synchronization. Both targets still generate all 128 output tokens. Full keeps all three flags. The report marks incomplete whole-request coverage. A failed model run or checkpoint mismatch stops separately. An interrupted capture without a completed request is preserved for inspection. Restarting the same command reuses completed requests. For a short fallback review the export and analysis errors in the terminal and per-run logs.

- `public/report.md` links to the paired, same-scale overview and two zooms per available mode. Ordinarily this produces six SVG figures. Each plots actual CPU, CANN and device lanes using bins. A marked bin contains at least one event, independent of its occupancy fraction. The whole-request figure marks token 1 and synchronized drain. The zooms align the last prefill submission and the first complete token-to-token decode interval.
- `public/*/operators.csv`, `public/*/summary.json` and the paired delta CSVs contain inclusive durations, calls, synchronization, copy families, device union/gaps, phase submission markers, allocator peaks and Full evidence checks. Memory sidecars in private storage retain their original detail. Event names or exporters may omit transfer byte counts. Fields without an observed source remain unqualified.
- `public/*/request.json` retains all target IDs, depths, hashes, route checks and config. `public/trace-index.csv` gives each raw trace digest and the relative locator of its private index. Fill the optional approved URI only once an external artifact has been released. The compact public archive omits stacks, local paths from profiler events, original traces and per-process logs.
- `private/<mode>-<window>-<arm>/` retains raw profiling data, the exported trace, private path index, configuration and logs for local inspection. If the report says PARTIAL, return the small failure logs or the named missing sidecar inventory. The original trace can remain on the server.

Return the compact output for checking and publication:

```bash
(cd "$OUT/public" && sha256sum -c SHA256SUMS --quiet)
tar -C "$OUT" -czf "$OUT/w3-b3-profile-summary.tar.gz" public
```

No hardware results are included with this runner. Clean speed measurements remain in the [frozen A/D pairs](https://github.com/NEMOyota/vllm-rlt/blob/6e436fcc49a6be6ef7509dfef9e1a9214b1ea4e1/performance/rounds-all.csv).
