# P1-09 short-output W4 validation

Run arm A at `0a5914f27f13e300d388f32ef229b0fb6b7bb602` and arm B at `7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b`. The shared harness imports the inference runtime from each exact checkout. It reuses the W4 donor, ordered target generator, primer, full warmup procedure, scheduler, greedy BF16 sampling, four loops and paged FIA. Each process warms the donor and one resident batch on the warm seed, then primes the measured shared prefix. The warm targets and the measured targets both generate four outputs. Timing starts at target submission after the primer.

The targets have 4096 input tokens, 3072 shared, 32 concurrent clients and four residents. A request can generate four tokens and retains its regular KV reservation. The pool has **5280 physical blocks**. The original workload formula would give 5140 at four outputs, so the harness supplies an explicit pool override. Page size is 16, prefill chunk is 256, and the batch-token budget is 1024. Both arms use seed 797543261 and the same checkpoint fingerprint. [W4 workload](../benchmarks/ascend_prefix_benefit.py) · [Launcher](../benchmarks/p109_prefill_dense.py)

## Running on 910B3 and 910B4

Run from an existing RLT clone on each server in the usual CANN/torch_npu environment. The two machines can run simultaneously. The commands below use fresh worktree paths. Existing clean worktrees at the exact revisions can be supplied directly. Set `MODEL` to the local Ouro-1.4B checkpoint.

```bash
git fetch https://github.com/NEMOyota/vllm-rlt.git refs/heads/experiment/ascend-prefix-hash-prefill
git worktree add --detach ../rlt-p109-short FETCH_HEAD
git worktree add --detach ../rlt-p109-old 0a5914f27f13e300d388f32ef229b0fb6b7bb602
git worktree add --detach ../rlt-p109-new 7bf47338e50b5eb1a47ef176fb40c9a27d6ef41b
cd ../rlt-p109-short
export MODEL=/absolute/path/to/Ouro-1.4B
export OUT=/workspace/rlt-pr1/p109-short-$(hostname)-$(date +%Y%m%d-%H%M%S)
ASCEND_RT_VISIBLE_DEVICES=0 python -m benchmarks.p109_prefill_dense \
  --baseline ../rlt-p109-old --candidate ../rlt-p109-new --checkpoint "$MODEL" --out "$OUT"
```

Each server runs six independent engines in sequence on the same physical card. The two timed pairs run AB and BA. A single A/B counting pass follows. All processes inherit the parent's full allowed CPU set and existing thread settings. The launcher checks affinity and applies no quota or thread cap. Keep the six arms together in the same container session.

Return `manifest.json`, `summary.json`, `r1-{A,B}.json`, `r2-{A,B}.json` and `audit-{A,B}.json`. A worker failure leaves its partial stage JSON when available, the named log and an INCOMPLETE summary. Each fresh invocation uses a new output directory.

## Reading the result

* The primary metric is 32 completed requests divided by synchronized target wall time. Actual prefill tokens/s uses the sum of the observed scheduler spans (expected 32768). Logical input tokens/s charges every submitted input token (131072). Both use whole-cohort wall time, which includes decode. TTFT and E2E are measured separately from each request's submission. Raw arrays follow target submission order.
* The timing pass clocks the outermost publication entry and installs no per-digest counting hook. A nested publish called by poll is charged to poll. Each entry also records total and outer call counts. Sum the three outer times for publication wall time and divide by 32 for the cohort cost per request. Poll includes empty checks. An individual request's latency can overlap this management work. The counting pass uses the identical target fixture and counts real digests as they are yielded. Lookup has its own counter. All outer entry counts, individual phase times, raw TTFT/E2E and generated IDs remain available in the arm JSONs. [Publication instrumentation](../benchmarks/p109_publication.py)
* Each target should have four 256-row spans at absolute starts 3072, 3328, 3584 and 3840. A covers 208+224+240+256 pages per request. B's first publication builds its local chain, covering 208 pages, and subsequent chunks normally add 16 each. Expected total publication hashes are **29696 and 8192**. The three forwarded generated tokens complete zero new pages. Both probe phases may see eviction. The B audit counts actual removal events, invalidations of nonempty active chains and digests repeated during the invalidated call. A records all repeated publication digests and reports its unavailable epoch fields as null.
* Structural checks cover input digest and order, per-request spans, full outputs across warmup/primer/target, hit lengths, FIA/SDPA counts and the drained pool. After all requests finish, check index-owned physical counts against the entire reference vector and verify the free list. Output differences retain their first differing token. Unexpected hash counts are reported with their measured epoch correction. Review the status before quoting paired timings.
* Read the changes for both same-card pairs separately. Positive request/s and negative TTFT or publication-time changes indicate improvement. Two concordant pairs on both machines support a workload-specific observation. If directions alternate or the changes are comparable to the replicate spread, record the boundary and close this experiment.
* The host section includes process CPU seconds, CPU utilization with one logical core equal to 100%, utilization divided by the allowed CPU count, driver-thread CPU utilization, activity on the allowed host CPUs, and visible cgroup quota/throttling deltas. Host CPU activity includes other tasks. A busy process alone does not establish a publication bottleneck. Compare baseline publication time as a fraction of cohort wall time, the absolute reduction, and the observed cohort time and TTFT changes.

## Historical P1-09 evidence

The original CPU run used 24 layers, four depths, 16-token pages and 256-token chunks. Wall and process CPU times below are cumulative publication milliseconds, each a median over three clean passes. Index membership probes equalled digest counts. [Original ten JSON files, byte-preserved](results/p109-hash/cpu-original-json.zip)

| Cold prompt | Hashes A / B | Wall ms A / B | CPU ms A / B | B retained chain bytes |
|---|---:|---:|---:|---:|
| 1024 | 160 / 64 | 0.566 / 0.520 | 0.577 / 0.532 | 568 |
| 4096 | 2176 / 256 | 3.303 / 1.504 | 3.318 / 1.515 | 2200 |
| 8192 | 8448 / 512 | 11.282 / 3.283 | 11.317 / 3.306 | 4216 |
| 32768 | 132096 / 2048 | 144.165 / 13.815 | 144.312 / 13.891 | 18232 |
| 131072 | 2101248 / 8192 | 2166.964 / 55.843 | 2167.077 / 56.131 | 67224 |

With 4096 prompt and 1025 generated tokens the finish step took 320 / 64 hashes and 0.628 / 0.358 ms wall. In the pressure case 320 entries were evicted. Two live B allocations invalidated their progress and rescanned 256 previously confirmed pages. The first two publication calls after eviction cost 288 hashes in both arms and 1.298 / 1.329 ms wall. The deferred 4096-token B case retained a 36952-byte token snapshot alongside a 2200-byte chain. These byte counts cover list storage and additional digest objects as defined by the original harness. The original candidate's targeted suite passed 109 tests with 8 skips. Its full suite passed 1481 with 939 skips.

The new host-only control uses the exact W4 lengths and pool, eight four-request waves, ready device-event stand-ins and the real KV manager from each revision. It preloads a donor and checks publication, lookup, references and release. A/B yielded 29696 / 8192 publication hashes, 6176 / 6176 lookup hashes, 988 / 988 entry removals and 21504 / 0 repeated publication hashes. B had zero live frontier invalidations in this ordering. Counts can move between poll and publish with different event readiness. This fixture does not measure NPU throughput or simulate warmup/engine scheduling. [A raw count](results/p109-hash/p109-dense-host-0a5914f.json) · [B raw count](results/p109-hash/p109-dense-host-7bf4733.json)

To recover every historical W3/W4 entry and its machine attribution, run the command below against each machine's **original** results directory. The extractor reads all four arm JSONs and checks them against each case's summary and the pinned A/B revisions. Old counters recorded outer calls. Only an omitted counter inside a present and verified stage is read as zero.

```bash
python -m benchmarks.p109_hash_history \
  --root /path/to/results/p109-910B3 --out /path/to/p109-history-910B3.json
```

Use the B4 results directory for the second invocation. Historical NPU phase totals require these original files. CPU fixture counts and theoretical values do not fill missing NPU observations.
