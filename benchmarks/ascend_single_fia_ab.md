# Single-request prefix-hit prefill on Ascend (P0-03)

Run on one assigned 910B3 or 910B4 per machine in the Ouro BF16 / CANN 9.0.0 environment used for `deb103d`. Each pair runs serially on the same physical card. Both arms use the same checkout, weights and paged-prefill configuration. Arm A restores the old single-range dispatch guard inside the benchmark. Arm B uses the production dispatcher. A new engine gives each arm its own KV pool and prefix state.

| Case | Input / output | HIT tokens | Target HIT prefill | Pool blocks | Expected HIT prefill calls A → B |
| --- | --- | ---: | --- | ---: | --- |
| W1 | 128 / 128 | 96 | 1 × 32 | 128 | 96 SDPA → 96 FIA |
| W3 | 4096 / 128 | 3072 | 4 × 256 | 2112 | 384 SDPA → 384 FIA |

Both cases use seed 797543261, 16-token pages, one resident, greedy sampling, four loops, packed prefill, a 256-token chunk limit, reserved KV and `allow_hf32=False`. OFF and MISS expect zero hits and zero prefill FIA calls, including W3's later cold chunks. MISS changes only the measured donor's first token to force a miss. The warm donor, full-length warm target and measured primer finish before the measured target is submitted. All target arms generate the same input from the W-series generator.

## Server commands

Choose the assigned card before starting. Run the following on each machine inside the original container, with the model already mounted. Override `MODEL` if the weights are elsewhere.

```bash
git clone --single-branch --branch experiment/ascend-single-fia-integration \
  https://github.com/NEMOyota/vllm-rlt.git rlt-p003-ab
cd rlt-p003-ab
# Use the full commit SHA from the review handoff when reproducing its results.
git switch --detach "${P003_REV:-$(git rev-parse HEAD)}"
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f /models/config.json ]; then MODEL=/models; else MODEL=/models/Ouro-1.4B; fi
OUT="$PWD/results/p003-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
set -o pipefail
python -m pytest -q --run-npu -m npu tests/test_ascend_varlen_prefill.py | tee "$OUT/npu-tests.txt"
python -m benchmarks.ascend_single_fia_ab bench --checkpoint "$MODEL" --out "$OUT/bench"
python -m benchmarks.ascend_single_fia_ab profile --checkpoint "$MODEL" --bench "$OUT/bench" --out "$OUT/profile"
python -m benchmarks.ascend_single_fia_ab audit --capture "$OUT/profile" --out "$OUT/audit"
```

### Read the benchmark results

Each case has four HIT pairs in alternating A/B order and two pairs per cold control, one in each order. That gives 32 full target requests on each machine. The target TTFT starts at submission and ends at first-token delivery. All targets finish 128 tokens. OFF/MISS have two control pairs each for preliminary regression screening.

| Reference → candidate | Question | Common rounds per case |
| --- | --- | ---: |
| A OFF → A HIT, B OFF → B HIT | Overall prefix benefit under each implementation | 2 each |
| A MISS → A HIT, B MISS → B HIT | Benefit of an actual hit with caching enabled | 2 each |
| A HIT → B HIT | Gain from single-request FIA | 4 |
| A MISS → B MISS, A OFF → B OFF | Impact on the two cold paths | 2 each |
| B OFF → B MISS | Additional latency with caching enabled on a miss | 2 |

`comparisons.csv` contains both absolute TTFTs and signed differences. `delta_ms = candidate − reference`, `change_pct = 100 × delta_ms / reference_ms`; a positive value for B OFF → B MISS measures additional miss latency. Positive `saved_ms` and `reduction_pct` indicate improvement. `summary.csv` gives median, minimum, maximum, number of observations and number improved in each cohort. Percentages are computed for each pair before aggregation. The legacy A OFF → A MISS comparison also appears in the correctness evidence. Each case and round has its own reference. Rounds 3 and 4 supply A/B HIT observations only.

`pair_status` applies to the two observations. `round_status` covers every observed comparison in that case and round. A single numerical mismatch, structural check failure or mismatch against the arm's first output makes the round `DIAGNOSTIC`. All eight performance contrasts have `ALL`, `PASS` and `DIAGNOSTIC` rows. Empty cohorts have a zero denominator and blank statistics. The overall `summary.json.status` retains any diagnostic round and the command returns a nonzero status. The completed output files remain available for the trace steps.

`agreement_totals` and `output_agreement` report complete-token-sequence matches over all comparisons, with denominators, individual contrasts and first differing token positions (1-based). Structural/repeat issues are counted separately. A/B totals include HIT, OFF and MISS. Cache ON/OFF totals compare HIT and MISS with the same arm's OFF. `diagnoses` records whether the legacy A arm already differed, whether the B arm newly differs from OFF, resolves the difference, or changes its signature. A candidate-specific difference assumes matched inputs and controls. A confounded or repeat-unstable comparison remains diagnostic. The baseline provides evidence for this input and stack; attribution to any particular BF16 kernel requires additional evidence.

`runs.json` includes output IDs, exit depths, finish reason, decode SDPA calls, live blocks after drain, actual hit lengths and prefill spans. For these 24-layer, four-loop single-request runs the expected decode count is `127 × 24 × 4 = 12192`. The same file records the effective cache, scheduler, execution, sampling, exit and stage configurations. `environment.json` identifies the checkout and contains SHA-256 for the model config, shard index when present, and each weight shard. Fingerprinting runs outside timing. `invocation.json` records the actual argument vector and working directory.

For an existing completed benchmark (including `af9df52`), recompute the eight contrasts offline. Use the original case/round settings and a new output directory. The report records the original measurement SHA when available, the SHA-256 of the raw runs, and whether detailed completion evidence was captured. Older files retain their original level of evidence.

```bash
python -m benchmarks.ascend_single_fia_ab report --bench "$OUT/bench" --out "$OUT/reported"
```

### Read the W1 traces

Only W1 HIT is captured, once per arm, between submission and first-token return with a 128-token budget. The script aborts the request after collection. Use the clean paired runs for formal TTFT.

* `audit.json` records framework FIA/SDPA calls and device tasks named FIA. A expects two K/V gathers (index length 128), one Q gather (length 32) and one output scatter per attention read. B expects zero across all 96 reads. The separate KV write scope counts host ATen operations, including necessary writes.
* Inside paged dispatch, outside the fused call, the audit counts the table preparation operations and the per-layer `aten::add` offset. Each operation has a host-inclusive duration. The W1 B capture expects 96 layer offsets. Async flow IDs can link a subset of mapping calls to device tasks. The report shows coverage and the duration of linked tasks; a missing link produces an unknown duration. Older captures without the new scope markers can still be audited and will require review for these fields.
* The host total includes nested profiler scopes. The host ATen subtotal covers operator events. Host and CANN API cumulative times are inclusive and can overlap with each other, nested operations and device execution. The union of visible NPU task intervals and its complement partition the TTFT window. A gap means that no device task was visible in the trace during that interval. `op_deltas.csv` lists counts and cumulative time for A and B with signed B − A differences, sorted by absolute time change within each track type and excluding benchmark annotations. `ops.csv` retains the shapes.

The NPU tests cover 15/17/31/33-token suffixes after real hits, a one-token fallback, W3's 3072-token hit followed by four 256-token chunks, cold continuations, mixed batches, and metadata after the same physical pages and request ID have been reassigned.

## Reparse the deb103d microbenchmark traces

Set `OLD` to the directory containing `w1-trace.json` and/or `w3-4-trace.json` from the earlier operator experiment. Run once per existing directory, selecting only the files present. This command can run offline with CPU PyTorch.

```bash
OLD=/path/to/existing/microbench/profile
python -m benchmarks.ascend_single_fia reparse --trace-dir "$OLD" \
  --cases w1 w3-4 --out "$OUT/micro-reparsed"
```

For a directory containing only `w1-trace.json`, use `--cases w1`. Offline summaries recover operator times and counts. The trace alone cannot reconstruct the original profiled-output comparison, which is recorded as `matches_unprofiled: null`.

## Files to return

| Directory | Files | Use |
| --- | --- | --- |
| result root | `npu-tests.txt` | Device checks and stack traces for failing tests |
| `bench/` | `invocation.json`, `environment.json`, `runs.json`, `pairs.csv`, `comparisons.csv`, `summary.csv`, `summary.json` | Recompute paired TTFT and inspect full outputs, route counts and differences |
| `profile/` | `invocation.json`, `environment.json`, `captures.json` | Confirm target identity, first token, reservation and route in each capture |
| `audit/` | `invocation.json`, `audit.json`, `ops.csv`, `op_deltas.csv` | Check readback operations, device tasks and window coverage |
| `micro-reparsed/` | `profile_windows.csv`, `profile_ops.csv`, `summary.json` | Recovered operator microbenchmark results |

Keep both W1 `trace_view.json` files and their raw CANN captures on the server for follow-up if the audit reports `REVIEW_TRACE`.

## W1 follow-up with eight independent workers

Run once on each eight-card server in the original CANN environment. Select the reviewed commit and set `MODEL` to the local Ouro-1.4B checkpoint. Run from the repository root with all eight NPUs available to the container.

```bash
MACHINE=910B3     # use 910B4 on the other server
MODEL=/models/Ouro-1.4B
OUT="$PWD/results/p003-w1-eight-$MACHINE-$(date +%Y%m%d-%H%M%S)"
python -m benchmarks.ascend_w1_eight_cards run --machine "$MACHINE" --checkpoint "$MODEL" --out "$OUT"
```

Cards 0–7 respectively run A_OFF, B_OFF, A_MISS, B_MISS, A_HIT, B_HIT, B_OFF and B_MISS. The launcher hashes the checkpoint once, sets single-card runtime visibility per worker, and pins each worker before importing Torch. It partitions the available CPU cores, keeps SMT siblings together where possible, and records any shared masks or pinning errors. Each child sees local `npu:0`, loads its own model and builds one engine. Workers start setup together after model loading. The existing W1 generator, BF16 with HF32 disabled, seed 797543261, 128-block KV pool with 16-token pages, and four loops are used throughout. Each worker runs one warm donor (one output), one full warm target (128 outputs), one primer (one output) and **one** measured target (128 outputs). The launcher collects no profiler trace.

The launcher produces the per-server summary automatically. Recalculate on the existing files with CPU Python:

```bash
python -m benchmarks.ascend_w1_eight_report --out "$OUT"
```

* `cards.csv` gives observed hits/rows, prefill SDPA/FIA, decode SDPA, released KV, setup wall times, target TTFT/TPOT/TPS/wall, and host measurements. For one request, TTFT is submission to first token, TPOT spans the following 127 tokens, and output TPS equals 128 divided by target wall time. Stage JSON files give wall-clock intervals, process CPU time and cgroup counter deltas. Cgroup limits/counters may be shared across workers. Inspect their paths and avoid summing them across cards.
* `comparisons.csv` shows the raw reference/candidate card readings and signed changes for all four metrics. Positive `improvement_pct` denotes faster execution. Cards 1/6 and 3/7 measure repeatability for B_OFF and B_MISS. The report lists the two OFF/MISS comparisons separately.
* `summary.json` checks all eight full outputs, input identity, actual dispatch, completion and KV release. It reports the target windows' common overlap and the observed max/min ratios. A ratio of at least 1.8 flags a possible roughly twofold difference in cold TTFT, all-card decode TPOT/TPS/wall, either repeat group, or the within-worker warm versus target TPOT. Warm and measured prompts differ. This threshold is a diagnostic screen. Report smaller spreads from the raw ratios, too. All timings remain available if an output differs or a worker fails.
* `npu-smi.jsonl` contains timestamped global inventories and available frequency, power and temperature readings with driver labels/units. The launcher resolves the physical boards 0–7 to runtime IDs with `npu-smi info -m` before spawning workers. It records both IDs. If the mapping is unavailable, it falls back to visibility IDs 0–7 and leaves the unverified board/chip fields null. An explicit conflicting mapping is reported before launch. It reads `info -t common` first and tries individual sensors for missing fields. Rated and current frequency keep their original labels. [Ascend frequency query](https://www.hiascend.com/document/detail/zh/mindcluster/60rc1/toolbox/toolboxug/toolboxug_0106.html). Missing mappings, unsupported commands or restricted management access limit telemetry; raw command output is retained. Match timestamps (seconds since epoch) to stage windows (`start_ns`/`end_ns`). CPU and NPU samples collected outside a target window describe a different stage.

Return `manifest.json`, `exit_codes.json`, `summary.json`, `cards.csv`, `comparisons.csv`, `npu-smi.jsonl` and the `card-*/{identity,stages,result}.json` files from each server. Include `card-*/worker.log` for failed workers. Functional status and timing spread are reported independently. This run ends after one cross-card observation per group assignment; a crossover run would require a separate decision. One target per process cannot establish a transition after a fourth target in the same process.
