# Incremental publication of full KV pages

Arm A is the cold-leaf experiment at `0a5914f27f13e300d388f32ef229b0fb6b7bb602`. Arm B carries the change in `KVCacheManager`. Both use the same scheduler, KV layout, SHA-256 key encoding, lookup limit, full-tail and generated-page policy.

## Design and attribution

HowardYangAI's Dory work introduced `allocation.prefix_keys`, an eviction epoch and independent writer-event barriers. We port its publication frontier and adapt its live-owner, event and hash-count regressions. Both community PRs were open when checked on December 1, 2026. Reconcile their eventual upstream versions before proposing this branch upstream. [Dory #190](https://github.com/InferMatrixLab/vllm-rlt/pull/190) · [Reference implementation](https://github.com/InferMatrixLab/vllm-rlt/blob/fa6e7a481a2d71fc1244d3d987a4b1dac826bd07/vllm_rlt/core/kv_cache_manager.py#L473) · [Cold-leaf eviction #217](https://github.com/InferMatrixLab/vllm-rlt/pull/217)

vLLM V1's request block hasher starts at the number of completed digests times the block size, takes the previous digest as the parent, and extends across full blocks in the request's combined token history. RLT also needs to prove the KV exists across depths and layers before adding a new entry. The RLT key stays SHA-256 of the parent digest followed by one page of little-endian signed 64-bit token IDs, starting with an empty parent. [vLLM V1 v0.11.0](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/kv_cache_utils.py#L576)

* `_index_prefix` resumes after the allocation's last confirmed page. An existing index entry advances the local frontier. A missing index entry advances it only after the written-prefix checks, physical references and cold-leaf parent link have been installed. A write gap can be retried. The consumer lookup still leaves its last token for forward.
* `_pop_prefix` advances the global epoch on actual removal. On the next publishable call each affected live owner restarts at the root. This also rescans unrelated chains after eviction. An idle allocation carries no maintenance cost until it publishes again. Lookup hits and LRU touches do not change the epoch.
* `_history_slice` reads only the needed part of the prompt and generated span. It includes a page straddling their boundary and stops before the last sampled token. A stable snapshot grows only for deferred publications. Every unfinished writer must complete, even if a later event completes first. Explicit suffix truncation clips saved history. Free drops pending work for the owner before the ID can be reused. Cache OFF never constructs a digest list or deferred snapshot. [Core](../vllm_rlt/core/kv_cache_manager.py) · [Targeted tests](../tests/test_incremental_prefix_hash.py)

## Running the experiment

Use different checkout paths for A and B. Run these commands from an existing RLT clone. The experiment writes each invocation to a fresh output directory.

```bash
git fetch https://github.com/NEMOyota/vllm-rlt.git refs/heads/experiment/ascend-incremental-prefix-hash
git worktree add --detach ../rlt-p109 FETCH_HEAD
git worktree add --detach ../rlt-p109-base 0a5914f27f13e300d388f32ef229b0fb6b7bb602
cd ../rlt-p109
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RUNS=/workspace/rlt-pr1/p109-$(hostname)-$(date +%Y%m%d-%H%M%S)
python -m benchmarks.incremental_prefix_hash cpu --baseline ../rlt-p109-base --out "$RUNS/cpu"
```

Each CPU worker imports the actual KV manager from its selected checkout. The host-only workload uses 24 layers, four planes, 16-token pages and 256-token chunks. It advances actual written frontiers without running model operations. Each arm has one instrumented counting pass and three independent uninstrumented timing passes (AB, BA, AB). Wall and process CPU clocks surround the publication method. Allocation, marking coverage, state checks, and teardown run outside those clocks. Counts cover SHA-256 calls and index membership tests in publication. The scratch donor used to create pressure sits outside both arms' measurements. The pressure row separates the first post-eviction publication for each of two active owners. The deferred case separately times enqueue and poll with one outstanding writer per chunk.

The CPU summary compares index keys and parent links, physical block IDs, references, hit lengths, free-list order, and full-pool reclamation between arms and across passes. Host metadata reports the shallow sizes of digest lists, additional digest objects not shared with index keys, and any deferred token-list snapshot. The snapshot shares token objects with the original history. These byte counts exclude interpreter object dictionaries, event objects, allocator slack and process RSS.

For an Ascend integration check run the following on each machine. Set `MODEL` to the mounted Ouro-1.4B checkpoint. W3 and W4 can run in parallel on separate physical cards while every A/B comparison stays on one card. Each case runs two target cohorts for timing (A, B) and two for hash attribution (B, A), one fresh process per cohort. The uninstrumented CPU timing and the Ascend TTFT measure different things.

```bash
export MODEL=/absolute/path/to/Ouro-1.4B
ASCEND_RT_VISIBLE_DEVICES=0 python -m benchmarks.incremental_prefix_hash npu \
  --cases W3 --baseline ../rlt-p109-base --checkpoint "$MODEL" --out "$RUNS/W3" &
w3_pid=$!
ASCEND_RT_VISIBLE_DEVICES=1 python -m benchmarks.incremental_prefix_hash npu \
  --cases W4 --baseline ../rlt-p109-base --checkpoint "$MODEL" --out "$RUNS/W4" &
w4_pid=$!
w3_status=0; wait "$w3_pid" || w3_status=$?
w4_status=0; wait "$w4_pid" || w4_status=$?
test "$w3_status" = 0 && test "$w4_status" = 0
```

The existing W-series harness supplies donor, warmups, target inputs, BF16, HF32 disabled, greedy four-loop sampling, paged FIA and seed 797543261. W3 has one client and resident with a 2112-block pool. W4 has 32 clients, four residents and 5280 blocks. Both have 4096 input, 3072 shared, 128 output and a 256-token chunk. The time pass takes a host clock at the outermost publication method boundary and performs no per-hash counting. The counts pass attributes each yielded digest to publication, deferred polling, or lookup. Poll time includes calls with no completed publications. Host durations overlap with parts of engine latency and should not be added to TTFT. [W-series fixture](../benchmarks/ascend_prefix_benefit.py)

Return `manifest.json`, `summary.json` and each arm JSON from each result directory. Each NPU arm retains full outputs by request and phase, cumulative target publication metrics, actual hit lengths, scheduled prefill rows, FIA/SDPA calls, TTFT and output throughput. Structural discrepancies yield FAIL. Output differences retain the first differing token and yield DIAGNOSTIC. A failed worker leaves its log and INCOMPLETE. One timing pair per case supports integration screening. Quantifying a change in NPU latency below run-to-run variability requires separate paired timings.
