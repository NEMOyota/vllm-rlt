# Ascend Prefix Cache final integration acceptance

## Frozen sources and evidence

Upstream `main` and its merge base with the candidate both resolved to `4821d47cec92aa1d7d2ec4be5f589d19b2794ae3` on 2026-12-01. Arm A uses that checkout. Arms B/C/D use `7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b`. The harness branch is a direct child of the candidate. Each hardware manifest records the exact three SHAs, the candidate runtime tree, harness file digests, weight shard hashes, plan, physical device mapping and affinity. Worker records carry the installed CANN, Torch and torch_npu versions. A future upstream rebase needs a new manifest and impact review.

| Feature | Revision or dependency | Attribution and evidence to retain |
|---|---|---|
| Ascend prefix opt-in | 606a60c | Ascend gating and tests reuse upstream lookup, per-depth storage, scheduling and attention |
| Fixed-pool residency | fdea21e, 0991023 | Experiment/configuration validated existing prefix-aware admission; historical W4 resident peaks 5 cold and 15 hot at 5280 blocks |
| Multi-request paged prefill | 0121044 | Ascend heterogeneous prefill dispatch on 16-token pages; mixed BF16 historical diagnostic retained |
| Single-request suffix FIA | 4590d41, af9df52 | Ascend single-hit dispatch; deb103d is the operator microbenchmark |
| Full tail publication | 3f246db, 0efa443 | Complete written donor pages may be published; consumers still compute their last token |
| Short primer | 0d0a212 | Benchmark policy to trim the donor to the effective shared prefix |
| Generated KV | e9a7e39 | Synchronous four-depth finish policy. Prior P1-07 BF16 DIAGNOSTIC remains disclosed |
| Cold leaf eviction | 1fd3ecd, 0a5914f | Port of HowardYangAI's [#217](https://github.com/InferMatrixLab/vllm-rlt/pull/217), head 24624ad, open at verification |
| Incremental hash | 7bf4733 | Adapts HowardYangAI's [Dory #190](https://github.com/InferMatrixLab/vllm-rlt/pull/190), head fa6e7a4, to extending histories and #217. Open at verification |

[Ascend #168](https://github.com/InferMatrixLab/vllm-rlt/pull/168) was merged. Its BF16 HF comparisons establish useful independent provenance. Its closed-loop timings, old candidate results and short-output P1-09 measurements have separate denominators. The 72bb113 short-output supplement changes benchmark files only. Before upstream submission, refresh community PR status and credit the corresponding upstream revisions.

## Seven acceptance categories

| Category | New integration case | Reused files or checks |
|---|---|---|
| Functional | A/B OFF, candidate MISS/HIT, partial branches, same allocator across turns, shared physical admission tables and complete drain | tests/test_ascend_prefix_cache_contract.py, tests/test_generated_kv.py, tests/test_generated_leaf_eviction.py, tests/test_incremental_prefix_hash.py |
| Numerical | Frozen 4b8bb5f generator: 30 cases × all 10 original seeds × four arms, one full 16-output generation per arm/case. Per-seed same-card comparisons AB, BC, BD, CD. Ten short generated-history comparisons plus the long representative case run cache-off/prompt-only/generated, with the original P1-07 KV/logits diagnostics on the reference seed | benchmarks/ascend_generated_kv.py, benchmarks/ascend_paged_prefill_probe.py, tests/test_ascend_checkpoint.py, tests/test_ascend_varlen_prefill.py |
| End-to-end performance | W1–W5, independent-process balanced orders, separate mechanism runs, per-request raw token arrival intervals | benchmarks/ascend_prefix_benefit.py, benchmarks/ascend_resident_observer.py, benchmarks/p109_publication.py |
| Boundaries | 1/15/16/17/31/32/33/255/256/257 donors, identical and longer consumers, one-output requests, post-pressure live-owner republication | tests/test_kv_cache.py, tests/test_prefix_growth.py, tests/test_ascend_kv.py, tests/test_incremental_prefix_hash.py |
| Compatibility | Real CLI subprocess, socket HTTP streaming/nonstreaming, early disconnect, worker reuse, rejected configs, packed/unpacked | tests/test_ascend_serving.py, tests/test_ascend_prefix_cache_contract.py, tests/test_ascend_compatibility.py |
| Regression | Full CPU and Ascend suites on baseline/candidate; assigned CUDA GPU suite on both. JUnit records actual passed/skipped/failed nodes and candidate vs upstream failure messages | tests/conftest.py, tests/test_npu_async.py, tests/test_stage_engine.py, tests/test_dory.py, tests/test_dory_gpu.py |
| Stability | S1 three W4 cohorts on one engine; S2 three waves of two history sessions with branch/cancel/immediate ID reuse and actual leaf eviction in a 48-block pool; S3 three hot/cold/revisit pressure cycles, preserved KV byte checks, then deterministic live-owner re-publication on the same manager | tests/test_ascend_phase2.py, tests/test_generated_leaf_eviction.py, benchmarks/ascend_leaf_eviction.py |

The numerical fixture retains known counterexamples including c4_h1/421559278 and total512_p256/114281796. Each seed is passed to the actual token generator. Matrix MISS primes a disjoint donor. HIT primes the historical donor and runs any specified churn before target submission. Historical numerical cases retain their original whole-prompt scheduling budget. The W-series uses 256-token chunks. The P1-07 diagnostic compares first logits, top IDs, margin, finite values, borrowed page identity, all layer/depth written frontiers and bitwise preservation of reused donor KV. Execution-shape differences, cached-copy fidelity and vendor-HF comparisons are reported separately. Token differences remain visible, including cases where the donor's generated history changes the second input.

## Performance protocol

| W | Input/output | Clients / allowed residents | Shared prefix | Pool (physical blocks) | Step token budget |
|---|---|---|---|---|---|
| W1 | 128/128 | 1/1 | 96 | 128 | 128 |
| W2 | 128/128 | 32/32 | 96 | 2112 | 4096 |
| W3 | 4096/128 | 1/1 | 3072 | 2112 | 256 |
| W4 | 4096/128 | 32/32 | 3072 | 5280 | 1024 |
| W5 | 1024/512 | 8/8 | 768 | 3456 | 2048 |

All arms use the same targets, submission order, physical KV pool, full reservation, BF16/HF32 off, greedy fixed four loops, synchronous single-stream packed ascend_eager, 16-token pages and last_exited. A has the upstream attention implementation and lacks the candidate's paged-FIA option and native SDPA counter. Upstream SDPA calls are counted in its audit. All arms run the same disjoint warm donor/targets, synchronize, drain, and release all benchmark-owned cache entries. Only D subsequently submits a measured primer containing exactly the shared prefix and generating one token. C starts with an empty index. Its later clients may hit earlier requests. W1 C is the strict single-request MISS control.

Each W gets ABCD and DCBA. W4 additionally gets BADC and CDAB, balancing each arm across the four positions. Each W also gets one separate audit per arm. Under the default eight-card mapping W1–W5 use physical cards 0–4; all four arms, repeats and audit of a workload share that card and CPU set. The timing wave finishes before the diagnostic wave. Numerical seeds are distributed round-robin. S1/S2/S3 use cards 5/6/7. Each card runs its lane sequentially. With fewer assigned cards the lanes fold modulo the number supplied. Each server's full plan has 48 timed workers, 20 performance audits, 40 numerical workers (30 independent engine fixtures each), 11 dialogue jobs, 3 stability jobs, 3 boundary/operator/HF jobs and 2 pytest suites. The two machines run independently.

Formal timing covers submission through synchronized cohort drain and records actual request-visible ITL, TTFT, TPOT and E2E. ITL samples are the intervals between consecutive token deliveries, TPOT is the per-request mean after its first token. Rates include the whole target cohort. Actual prefill tokens/s uses scheduled rows; input+output tokens/s counts all logical input and emitted output. Inclusive D metrics add primer wall time to the denominator and count target outputs. The separate audit measures physical ownership and reachability, counts publication/lookup digests, times outer publication entries with counting enabled, and records evictions, reclaimable blocks actually freed, peak live digest/snapshot list sizes and time-weighted residence. Queue time ends at successful physical admission. Admission-to-finish includes interleaving. Host executor-submit time and stream event intervals around submit describe different portions of execution; shared-batch intervals cannot be summed into individual request latency. Published management timings include audit overhead. Full traces are outside this protocol.

Results retain raw values, same-card paired deltas, median and range. A pair with a missing or unsuccessful mechanism audit stays outside the formal summary. Numerical differences in full IDs, exit depths or finish reason, or differences across repeats, exclude affected pairs from formal performance summaries. AB flags repeated same-direction OFF regressions (default engineering review threshold 5%, configurable). That threshold does not establish statistical significance. The attached XML comparison retains matching upstream failures for review; a shared failing test name alone does not establish causality.

## Commands

From an RLT clone create three distinct clean worktrees. Existing clean pinned worktrees can be reused.

```bash
git fetch https://github.com/NEMOyota/vllm-rlt.git refs/heads/test/ascend-prefix-final-acceptance
git worktree add --detach ../rlt-phase2 FETCH_HEAD
git worktree add --detach ../rlt-phase2-upstream 4821d47cec92aa1d7d2ec4be5f589d19b2794ae3
git worktree add --detach ../rlt-phase2-runtime 7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b
cd ../rlt-phase2
export RUNS=/workspace/rlt-pr1/phase2-$(hostname)-$(date +%Y%m%d-%H%M%S)
python -m benchmarks.ascend_phase2 plan --out "$RUNS/plan"
```

For local checks use the project's Python environment with Ruff, pytest and pre-commit on PATH. The CUDA command records SKIP with no assigned device. Run it on a CUDA host with `CUDA_VISIBLE_DEVICES` explicitly set to the assigned device for hardware results.

```bash
python -m benchmarks.ascend_phase2 cpu --baseline ../rlt-phase2-upstream --out "$RUNS/cpu"
python -m benchmarks.ascend_phase2 cuda --baseline ../rlt-phase2-upstream --out "$RUNS/cuda"
```

On each assigned Ascend host set `MODEL` to the prepared local weights. The optional `--hf-snapshot` is a local trusted copy of ByteDance/Ouro-1.4B at 574fa66cb8bf5abdc979642d01cf2b79b16bfab1, including vendor Python and identical model weights. The independent HF comparison uses eager BF16, fixed final loop and full-history greedy generation on one representative input. Without this snapshot its status is SKIP. No code or weights are downloaded on the servers.

```bash
export MODEL=/absolute/path/to/Ouro-1.4B
python -m benchmarks.ascend_phase2 npu \
  --baseline ../rlt-phase2-upstream --candidate ../rlt-phase2-runtime \
  --checkpoint "$MODEL" --cards 0,1,2,3,4,5,6,7 --out "$RUNS/npu"
```

Use `--sections performance`, `numeric`, `special`, `regression`, or `stability` (space-separated) to split reservations. Give each invocation a new directory. Each process has a configurable two-hour timeout. Preserve the complete output directories. Rebuild reports or combine CPU, CUDA and both machines' results on the analysis host:

```bash
python -m benchmarks.ascend_phase2 report --out "$RUNS/npu"
python -m benchmarks.ascend_phase2 combine --out /path/to/new-combined \
  --inputs /path/to/cpu /path/to/cuda /path/to/B3/npu /path/to/B4/npu
```

Each run includes manifest.json, worker JSON/logs (plus pytest XML where relevant), summary.json, REPORT.md, jobs.csv, arms.csv, numerical.csv and performance.csv. CPU/CUDA regression details are in checks.json. NPU socket service logs are retained in npu-tests-A-artifacts and npu-tests-B-artifacts where produced. A failed or missing arm prevents a complete aggregate. Missing hardware, model dependencies and unexecuted cases remain visible. Do not claim long-duration production stability from three cycles, general BF16 equality from passing samples, or device parity before B3/B4 results arrive. Direct ROCm execution and real Dory checkpoints require separately available hardware/weights. Historical P1-09 short-output throughput is a supplemental result with its own runtime fingerprints.

## Rechecking the B3 delayed-delivery failure

Upstream commit `756f7bf` schedules one recurrent decode depth per submission. At
`4821d47` and `7bf4733` the original NPU test expected four completed loops after
one recurrent submission. The revised test holds the host delivery event pending,
checks depths 1, 2, 3 and 4 in successive submissions, and requires three final
tokens with exit depths [4, 4, 4]. It exercises asynchronous Ouro with caching off.

On B3 the focused recheck runs the same node once per revision on physical card 7.
It uses the test's small model and writes new logs, XML and JSON alongside the
original acceptance run. Each arm produces a delayed-A-steps.jsonl or delayed-B-steps.jsonl
file with scheduled phase, planned and completed depth, host token IDs, pending CODA,
first-ticket event readiness, attempted held-event synchronizations and final exit depths.
Run from the updated harness checkout:

```bash
python -m benchmarks.ascend_phase2.regression \
  --baseline ../rlt-phase2-upstream --candidate ../rlt-phase2-runtime \
  --card 7 --out "/workspace/rlt-pr1/b3-delayed-$(date +%Y%m%d-%H%M%S)"
```

Both the focused recheck and subsequent full NPU suites run from disposable local
clones of the frozen revisions, with only tests/test_npu_async.py supplied by
the harness. The result records the runtime revision and tree, the original test
blob and the revised test digest. Cite a recheck against its own evidence. The
original run retains its FAIL and numerical DIAGNOSTIC records.
