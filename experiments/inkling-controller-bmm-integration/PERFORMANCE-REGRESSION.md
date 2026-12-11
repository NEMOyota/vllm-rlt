# Fixed-KV performance qualification

54 fixed-KV formal windows qualified for comparison. The 18 completed 90% memory-budget windows are archived separately in scope; 36 further windows are NOT RUN. The memory-budget series has no three-round comparison. Arm C0 uses native BMM. CH invokes the archived blend through an instance-specific reference subclass. C1 uses the production binder. All three use sparse capture and padding. Each service warms each workload before timed calls. Dedicated route diagnostics follow timed calls.

|Budget|Workload|C|C0 tok/s|CH tok/s|C1 tok/s|C1 vs C0|C1 vs CH|
|---|---|---:|---:|---:|---:|---:|---:|
|fixed|azure|32|366.37|367.39|366.36|-0.00%|-0.28%|
|fixed|azure|64|399.10|400.30|398.21|-0.22%|-0.52%|
|fixed|dynamic|64|761.07|762.93|767.06|+0.79%|+0.54%|
|fixed|dynamic|128|869.72|859.81|851.06|-2.15%|-1.02%|
|fixed|fixed|1|90.51|87.66|87.13|-3.74%|-0.61%|
|fixed|mixed|8|97.73|98.10|95.43|-2.35%|-2.73%|

Throughput is total actual output tokens divided by the client window duration. ITL includes only requests with one token per observed event. Raw windows contain timestamps and generated token IDs. The table requires three rounds per arm. Empty cells or missing configurations have no qualified performance comparison.


## Performance interpretation


## Resource observations

- fixed C0, per-rank graph count ['55'], blocks ['3072'], effective KV tokens ['13,919'], capture bytes (222298112, 222298112), capture seconds (9.37, 9.49), total peak device MiB (13539, 13541).
- fixed CH, per-rank graph count ['55'], blocks ['3072'], effective KV tokens ['13,919'], capture bytes (220200960, 220200960), capture seconds (10.54, 10.66), total peak device MiB (13539, 13539).
- fixed C1, per-rank graph count ['55'], blocks ['3072'], effective KV tokens ['13,919'], capture bytes (220200960, 220200960), capture seconds (10.55, 10.6), total peak device MiB (13539, 13539).
- memory C0, per-rank graph count ['55'], blocks ['7376'], effective KV tokens ['33,420'], capture bytes (222298112, 222298112), capture seconds (7.54, 7.57), total peak device MiB (18607, 18607).
- memory CH, per-rank graph count ['55'], blocks ['7376'], effective KV tokens ['33,420'], capture bytes (220200960, 220200960), capture seconds (8.74, 8.78), total peak device MiB (18709, 18709).
- memory C1, per-rank graph count ['55'], blocks ['7376'], effective KV tokens ['33,420'], capture bytes (220200960, 220200960), capture seconds (8.69, 8.71), total peak device MiB (18737, 18737).

## Runtime JIT evidence

- C0: 0 logged bmm_kernel runtime JIT warnings. Window classifications {}.
- CH: 4 logged bmm_kernel runtime JIT warnings. Window classifications {'warmup': 4}.
- C1: 4 logged bmm_kernel runtime JIT warnings. Window classifications {'warmup': 4}.

These are logged events from the native JIT monitor. The engine timestamps have one-second resolution. Events near a window boundary remain ambiguous. The monitor does not provide an isolated compile latency. The historical reference uses the archived kernel and blend body in the same source baseline via a reference subclass. Separate process starts, request scheduling and ordinary run-to-run variation remain in the measurements. These comparisons do not isolate Python method dispatch time.

## Instance binding versus historical blend at fixed KV

|Workload|Throughput|TTFT P95|TPOT P95|ITL P95|ITL P99|
|---|---:|---:|---:|---:|---:|
|azure C32|-0.28%|+1.31%|+0.16%|+4.26%|-0.09%|
|azure C64|-0.52%|+1.99%|+1.06%|-2.08%|-6.51%|
|dynamic C64|+0.54%|-2.93%|+13.76%|+77.86%|+12.81%|
|dynamic C128|-1.02%|-0.12%|+0.31%|-10.45%|-2.54%|
|fixed C1|-0.61%|+1.35%|+0.46%|+1.57%|+1.40%|
|mixed C8|-2.73%|+4.62%|+23.46%|-7.51%|+10.49%|

The workload median throughput change is -0.57%, with -2.73% to +0.54% across cells. Each cell uses three unprofiled rounds per implementation. No equivalence margin or statistical power target was prespecified. Interpret the estimates and the per-window spread directly. Raw latency values and ITL coverage are in performance-windows.csv.
