# Reusing generated KV across Ouro turns on Ascend

## Publication and ownership

The parent revision is `0d0a2126d7cab936dbb40327656bf05eb53eb2aa`. The switch that already enables prefix caching also enables finish-time publication for supported 16-token Ascend engines. The benchmark suppresses finish publication locally for its prompt-only control. There is no additional production configuration.

1. The Ascend engine and request guards require BF16 Ouro, four loops, greedy sampling, ordinary prefill, synchronous single-stream execution, local `ascend_eager` and fully reserved `last_exited` KV. The generated-page policy additionally checks the block size. [Engine construction and admission](../vllm_rlt/engine/stage_engine.py)
2. The synchronous step collects the CODA result before the scheduler processes the sampled token. Collection waits for the completion event if present. On normal LENGTH or STOP, `StageEngine._finish` polls pending prompt publications and indexes generated pages while the request still owns its allocation. Then `Scheduler.finish` releases request references. ABORT skips finish-time publication. [Engine step and finish](../vllm_rlt/engine/stage_engine.py) · [Submission.collect](../vllm_rlt/worker/model_runner.py) · [Scheduler.finish](../vllm_rlt/core/scheduler.py)
3. For a prompt of length P and G sampled outputs, the processed frontier at normal finish is P + G − 1. The last sampled ID first gets forwarded if it appears in a later request. When decode completes at least one extra page, `publish_generated_prefix` passes the processed history to the existing `publish_prefix`. The chained token hashes identify whole logical pages. Publication needs contiguous coverage through each page end at every layer of all four depths. The cache takes references to the existing physical pages before release. A later lookup still reserves the consumer's last token for computation. [KVCacheManager](../vllm_rlt/core/kv_cache_manager.py)

The previous experiment used the same finish hook with a separate feature flag. SGLang v0.5.5 also excludes the final sample and inserts page-aligned token history at request finish. Dory #190 checks completeness for each owning plane and layer plus validity of the page before retaining references. Ouro already tracks contiguous writes for every layer of each of its four planes. This implementation uses RLT's existing pool, hash chain and eviction. [Historical implementation](https://github.com/NEMOyota/vllm-rlt/commit/06bea11c88d8925ca67b0ca8dd2d5e1cbc23cca2) · [SGLang cache_finished_req](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/mem_cache/radix_cache.py#L338) · [Dory publication](https://github.com/InferMatrixLab/vllm-rlt/blob/fa6e7a481a2d71fc1244d3d987a4b1dac826bd07/vllm_rlt/core/kv_cache_manager.py#L536)

## Server experiment

Run on each B3/B4 host in its configured CANN/PyTorch environment. In an existing clone, fetch the branch and use a new worktree to preserve the checkout used by other tests. Use a fresh output directory for every run.

```bash
git fetch https://github.com/NEMOyota/vllm-rlt.git refs/heads/experiment/ascend-generated-kv-reuse
git worktree add --detach ../rlt-p107 FETCH_HEAD
cd ../rlt-p107
export MODEL=/absolute/path/to/Ouro-1.4B
export RUNS=/workspace/rlt-pr1/p107-$(hostname)-$(date +%Y%m%d-%H%M%S)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m benchmarks.ascend_generated_kv perf --checkpoint "$MODEL" --out "$RUNS/perf"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m benchmarks.ascend_generated_kv diagnose --checkpoint "$MODEL" --out "$RUNS/diagnose"
```

Run the commands sequentially on each host, even if `perf` returns a numerical discrepancy. Servers can run concurrently. Each performance arm starts a fresh process and engine with one visible device (`npu:0`). Short pairs run concurrently on cards 0/1, long pairs on 2/3. For each workload, one card runs ABC and another CBA. All arm pairs are compared in both orders on the same card within their respective rounds. B occupies the middle position in both rounds. Each host runs 12 timed dialogues, 24 measured requests, on four cards. A separate diagnostic run distributes ten historical short seeds and one long case (797543261) across eight cards. Each diagnostic job runs three fresh engines sequentially using the same loaded weights. The first listed card starts the long job. Fewer available cards can process jobs serially by setting the visible-device list.

All arms use the same 896-block physical pool (four planes), 16-token pages, a 256-token prefill chunk and step budget, one resident, fixed four loops, greedy BF16, and Paged FIA enabled. Each engine first runs a disjoint 256-token prompt and a 288-token continuation with two outputs each. The measured first request must have zero hits. The second prompt is the first prompt, **all actual sampled IDs including the final one**, then the seeded suffix. All three arms and all rounds use the seed in the actual prompt and suffix generator from the historical short test. Each worker records exact prompt, suffix, both outputs, the second input hash, schedules and device information.

| Workload | Turn 1 prompt + output | New suffix | Turn 2 input / output | A/B/C expected hits | A/B/C expected rows | A/B/C expected chunks | A/B/C expected prefill FIA calls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short | 128 + 64 | 8 | 200 / 128 | 0 / 128 / 176 | 200 / 72 / 24 | 1 / 1 / 1 | 0 / 96 / 96 |
| Long | 1024 + 512 | 128 | 1664 / 128 | 0 / 1024 / 1520 | 1664 / 640 / 144 | 7 / 3 / 1 | 0 / 288 / 96 |

A disables caching, B caches prompt pages, C also caches generated pages. C should publish 3 additional short pages (12 physical blocks), or 31 long pages (124 physical blocks). The measured frontier, hit lengths, page identities, pool refcounts and chunk/call counts determine structural success.

For a quick real-weight lifecycle check on one available card, this test uses the same ID in three successive requests and then changes a token inside a formerly shared page.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 VLLM_RLT_OURO_CHECKPOINT="$MODEL" python -m pytest -q --run-npu tests/test_ascend_prefix_cache_contract.py::test_generated_pages_follow_three_real_turns_on_ascend
```

## Reading the results

- `manifest.json` records the source revision, working-tree status, checkpoint file hashes, launch command, seed and card assignments. Each case/round directory contains arm JSONs and worker logs.
- `perf/summary.json` contains all pairs, first differences and cross-round checks. `perf/paired.csv` contains per-workload, same-card paired medians when eligible pairs exist. A positive saved percentage means lower latency for the second arm. Start with B/C long, then A/C. Read second-turn TTFT alongside first-turn publish wall/CPU time and two-turn E2E. Two-turn E2E sums both request lifetimes and excludes the between-turn audit. Raw arm JSON includes both turns' TTFT, TPOT, wall and E2E times. `publication` has an entry per actual finish publication call. A and B make zero such calls.
- `diagnose/summary.json` records all first and second turn output differences. Each job contains full first-token logits of the **second turn** in three small `*-first-logits.pt` files and `A-B-numeric.json`, `A-C-numeric.json`, `B-C-numeric.json`. These record Top-1 IDs, maximum logit difference, and K/V maximum and mean absolute differences and bitwise equality for each depth/layer. The comparison interval is [128,176) or [1024,1520). B computes this interval at turn-two prefill. C snapshots its cache-owned donor pages after turn-one decode. At the first LM-head call of turn two, it verifies every reused K/V bit against the donor snapshot. The same hook samples A and B after their turn-two prefill, before later decode steps. Read B/C to isolate the added reuse and A/B to quantify the prompt-only baseline. Tensor copies occur only in diagnostics. Nonzero KV error can coexist with identical greedy outputs.
- `PASS` covers required structure and identical token outputs. It does not certify bitwise KV equality or general BF16 equivalence. Output divergence is `DIAGNOSTIC`, structural errors are `FAIL`, missing workers are `INCOMPLETE`. Unequal histories suppress performance comparisons for the whole triplet, while raw observations remain available. Comparable pairs with different outputs or inconsistent repeated outputs are diagnostic. No numerical tolerance is used to promote divergent tokens to PASS.
