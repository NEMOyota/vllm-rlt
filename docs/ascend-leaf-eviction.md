# Prefix-chain eviction under fixed KV capacity

The dependency commit ports HowardYangAI's [RLT PR #217](https://github.com/InferMatrixLab/vllm-rlt/pull/217) from [24624ad](https://github.com/InferMatrixLab/vllm-rlt/commit/24624ad352398ffb4d7bfc5e5a4b8be7e80c5101) onto the Ascend generated-KV [baseline e9a7e39](https://github.com/NEMOyota/vllm-rlt/commit/e9a7e39f15671c0e5e7159182be0d96b2c039d2c). Review the port separately from the Ascend validation commit. When preparing an upstream PR, check the merge status of #217 and use its upstream revision as the dependency.

## Integration

Each published page stores its parent and a count of direct children. Lookup and publication update a logical use clock. A heap entry is valid only while the page is a leaf and its timestamp is current. Removing the last child makes the parent eligible at the parent's own use time. Touching a leaf rebuilds an oversized heap when its size exceeds twice the index size plus eight. These are the community PR's rules. An eviction drops the cache reference. An active request may still own the physical blocks, so the allocator can evict several entries before enough blocks become free. [KV manager](../vllm_rlt/core/kv_cache_manager.py)

The port retains the Ascend branch's publication frontier. All layers and depths must have written a page before publication. A page-aligned prompt can publish its complete last page. At normal finish, completed decode pages can extend the same chain, excluding the last sampled token. Consumer lookup still leaves that consumer's final token to compute. The upstream 256-page complexity test uses a partial final page in this port so it exercises exactly 256 indexed pages. [Upstream regressions](../tests/test_prefix_growth.py) · [Generated-page and live-owner regressions](../tests/test_generated_leaf_eviction.py)

## Workload and expected mechanism

Both arms enable prefix caching. Arm A runs the original LRU from the baseline checkout; arm B runs the port from the candidate checkout. Each arm uses fresh weights and engine state in its own process. After identical cold and suffix warmups, the harness clears warmup cache references. The donor has a 32-token prompt and 65 real generated outputs. Four fixed loops write KV for 96 tokens, including the full 32-token prompt and 64 generated tokens. This gives six logical pages and 24 physical blocks. A disjoint cold request with a 96-token prompt and one output reserves 24 physical blocks. The revisit contains all 97 donor IDs and seven new tokens, and generates 16 outputs.

| Pool (physical blocks) | Donor pages removed | Actual blocks expected to reach zero | A/B surviving **reachable donor** pages | A/B revisit hits | A/B revisit prefill rows |
| --- | --- | --- | --- | --- | --- |
| 44 (light) | 1 | 4 | 0 / 5 | 0 / 80 | 104 / 24 |
| 40 (medium) | 2 | 8 | 0 / 4 | 0 / 64 | 104 / 40 |
| 32 (heavy) | 4 | 16 | 0 / 2 | 0 / 32 | 104 / 72 |

The CPU three-capacity A/B reproduced every count in the table. Both arms produced identical complete outputs for the donor, cold request and revisit at all three capacities. Ascend BF16 output equality and TTFT are separate hardware measurements.

The worker snapshots the index before pressure, immediately after its allocation claim, and after the cold request publishes six pages. Reachability is reconstructed from the known token histories without refreshing LRU order. A post-pressure global count includes both chains. For the medium pool it should show ten entries in both arms, four unreachable in A and zero in B. Physical reclamation counts actual transitions from one reference to zero inside the pressure claim, before reallocation. At the first target token, after reading the TTFT clock, the worker checks the live request's block tables and shared refcounts. After each request it checks owners, free list, active allocations and pending publications.

## Running the comparison

On each server in the existing Ascend environment, from a clone of RLT, use fresh worktree paths. Reuse a clean existing baseline checkout at e9a7e39 if available.

```bash
git fetch https://github.com/NEMOyota/vllm-rlt.git refs/heads/experiment/ascend-prefix-leaf-eviction
git worktree add --detach ../rlt-p108 FETCH_HEAD
git worktree add --detach ../rlt-p108-lru e9a7e39f15671c0e5e7159182be0d96b2c039d2c
cd ../rlt-p108
export MODEL=/absolute/path/to/Ouro-1.4B
export RUNS=/workspace/rlt-pr1/p108-$(hostname)-$(date +%Y%m%d-%H%M%S)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m benchmarks.ascend_leaf_eviction npu \
  --baseline ../rlt-p108-lru --checkpoint "$MODEL" --out "$RUNS/npu"
```

B3 and B4 may run simultaneously. Only medium pressure runs on NPU. Physical card 0 runs A then B, and card 1 runs B then A in parallel. Each machine executes four timed revisit requests. All arms use native BF16, greedy sampling, 16-token pages, four loops, the same 40-block pool, the same weights and paged prefill enabled. Submit-to-first-token latency includes admission. Index audits and tensor comparisons are outside this window. A positive saved percentage means that the leaf policy reduced TTFT. Two pairs on one workload establish a case-specific observation.

The CPU command exercises all three capacities with the same workload on a small FP32 Ouro. It activates the four-depth finish policy on the CPU reference engine. CPU timings do not measure NPU performance.

```bash
python -m benchmarks.ascend_leaf_eviction cpu --baseline ../rlt-p108-lru --out "$RUNS/cpu"
```

Return `manifest.json`, `summary.json`, and the four NPU arm JSONs under `1-medium/` and `2-medium/`. Worker logs are available alongside each JSON. The manifest identifies both source SHAs and hashes the model files. Every arm saves full inputs and outputs, per-stage refcount audits, physical block IDs, index reachability, revisit hits, rows, TTFT, and attention call counts. Structural errors yield FAIL, missing workers yield INCOMPLETE, and output discrepancies yield DIAGNOSTIC with their first token position. Only two structurally valid pairs with identical outputs and repeatable histories contribute to the formal paired median.

## W3-like long-prefix pressure supplement

Use `--w3` to select just this experiment. The seed is 797543261. Donor, pressure and revisit each submit 4096 input tokens; their output budgets are 1, 1 and 128. The first two requests therefore publish exactly 256 complete pages each. Pressure diverges from the donor on its first token. Revisit shares the first 4080 donor tokens and branches on its last page. A read-only check verifies 4080 reusable tokens before pressure. This distinguishes eviction from the input's own common-prefix limit.

The fixed pool is **1792 physical blocks** across four depths. After the donor there are 768 raw free blocks. Pressure needs 1024, so both arms must release 256 blocks (64 logical pages). The 256 new pressure pages and 192 retained donor pages fill the index. LRU leaves P65–P256 inaccessible; the leaf policy leaves P1–P192 reachable.

| Revisit check | A (original LRU) | B (#217) |
| --- | ---: | ---: |
| Reachable / unreachable entries immediately after pressure | 256 / 192 | 448 / 0 |
| Cached tokens | 0 | 3072 |
| Actual prefill rows / 256-row chunks | 4096 / 16 | 1024 / 4 |
| Expected paged FIA calls on 24-layer Ouro | 0 | 384 |
| Additional physical blocks required at revisit admission | 1056 | 288 |

Both engines receive the full 128-token revisit output budget. Warmup covers a 4096-token cold request and a 3072-hit suffix request, then drains the warmup cache. The harness checks actual absolute chunk spans, complete greedy outputs, four-loop exit depths, shared block identities, refcounts and resource release. The formal TTFT is host submission to first output; it includes the real admission and carries no per-victim timer. Inspect each same-card pair along with the median. Any token divergence or inconsistent repeat retains DIAGNOSTIC, with raw timings and the first differing position. PASS requires output agreement; measured TTFT can move in either direction.

### Eviction CPU measurements

- `pressure_eviction_thread_cpu_ms` measures the native pressure claim on the worker thread from the first victim-selection call through the last reference release. Index scans for the audit, admission budget checks, and subsequent allocation are outside the interval. The interval includes the small Python timing wrappers.
- `revisit_replay_eviction_thread_cpu_ms` measures the same interval on an isolated copy of the host allocator metadata. Capture occurs before submitting the target. Replay occurs after the complete target, uses the actual checkout's lookup and allocation, and must reproduce the full live block tables and drain cleanly. This avoids per-victim probes in formal revisit TTFT. The copy shares the tensor pools and the replay performs no KV reads or writes. Report this number separately from live pressure CPU and from device time.
- The arm JSONs retain the victim counts and the physical IDs that reached zero. The NPU runs use real Ouro-1.4B BF16 weights; CPU calibration uses a small, fixed-seed BF16 Ouro. CPU TTFT cannot establish a B3/B4 latency gain.

### Running on the two hosts

From the original clean `rlt-p108` worktree, keep it at `0a5914f` and the sibling `rlt-p108-lru` at `e9a7e39`. Use a fresh sibling checkout for the updated harness. The manifest records the harness SHA separately from both runtime SHAs.

```bash
git fetch https://github.com/NEMOyota/vllm-rlt.git refs/heads/experiment/ascend-prefix-leaf-eviction
git worktree add --detach ../rlt-p108-w3 FETCH_HEAD
cd ../rlt-p108-w3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MODEL=/absolute/path/to/Ouro-1.4B
export OUT=/workspace/rlt-pr1/p108-w3-$(hostname)-$(date +%Y%m%d-%H%M%S)
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m benchmarks.ascend_leaf_eviction npu --w3 \
  --baseline ../rlt-p108-lru --candidate ../rlt-p108 --checkpoint "$MODEL" --out "$OUT"
```

Each server runs two independent same-card pairs in parallel (card 0 A then B, card 1 B then A); every arm has a new process and engine. Return `manifest.json`, `summary.json` and both arm JSONs under `1-w3/` and `2-w3/`. To reproduce the CPU calibration, use `cpu --w3` with the same two runtime checkouts, omit `--checkpoint`, and choose a fresh output path.
