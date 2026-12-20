# How to read and verify the TP results

[English briefing](MERGE-REVIEW.md) · [中文汇报](MERGE-REVIEW.zh-CN.md) · [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) · [Review heads](reports/STATUS.md)

> **Methods for Studies 01 and 02.** See [Study 03](QUALIFICATION.md) for a new native control, the full fixed-depth W1–W7 matrix and the [standalone #294 checks](PR4-LOCAL.md). The numbers below remain tied to the original builds and services.

[Performance wiki](README.md) · [Service arguments](data/tp2/plan.json) · [Request manifest](data/tp2/requests.csv) · [Joint windows](data/tp2/windows.csv) · [Retest windows](data/retest/windows.csv) · [Data index](data/comparison/README.md) · [CPU regression](#cpu-regression)

## Builds

All main runs used **Inkling-2 Mini VarLoop** (checkpoint revision prefix `657b53b`), BF16, three full Core passes, independent KV per pass, and [vLLM `6b013f5`](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49).

| Source | Commit | Incremental scope |
|---|---|---|
| Upstream | [`7a4070d`](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411) | Plugin2 baseline |
| PR1 | [`15e8560`](https://github.com/NEMOyota/vllm-rlt/commit/15e856083a5952c9cbca0e66646557e9f2a2dfec) | 1 commit, 12 files, +607/−32 |
| PR2 | [`7d8f533`](https://github.com/NEMOyota/vllm-rlt/commit/7d8f5339b3092c14da10ccce09799575cb9fc7ca) | 3 commits on PR1, 12 files, +875/−3 |
| PR3 | [`0c4ee3f`](https://github.com/NEMOyota/vllm-rlt/commit/0c4ee3f83557b5af683f3cac7361b336fb691139) | 2 commits on PR1, 16 files, +2,413/−14 |
| F | Local merge `a10291c` | Tree `3b93601bdeac14390f92d8f55df80a421a6a6110` |
| G1–G3 | Local merge `39f2d56` | Separate scheduling experiments, data only |

**PR mapping.** [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) matches the archived PR1 revision. [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) and [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) describe the changes evaluated as PR2 and PR3. Their review heads at publication were [`bf81f8d`](https://github.com/NEMOyota/vllm-rlt/commit/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d) and [`a3aff04`](https://github.com/NEMOyota/vllm-rlt/commit/a3aff04c0f014d27bcb3509d56668ef00cba6bfe). The H100 trees above predate changes to executor selection and prefill configuration. Reply rotation was enabled explicitly. In the reviewed #292 configuration it remains opt-in. #293 chooses the prefill route automatically once the user supplies capacities. Draft [#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) is the submitted scheduling change. Studies 01 and 02 used earlier scheduling prototypes. See the [current head comparisons](profiles/README.md) and [the combined measurements](reports/W1-W7.md).

To reconstruct F without altering a working branch, fetch the **tested commits** in a Git repository with Git 2.38 or later.

~~~bash
p2=7d8f5339b3092c14da10ccce09799575cb9fc7ca
p3=0c4ee3f83557b5af683f3cac7361b336fb691139
git fetch https://github.com/NEMOyota/vllm-rlt.git "$p2" "$p3"
git merge-base "$p2" "$p3"
git merge-tree --write-tree "$p2" "$p3"
git merge-tree --write-tree "$p3" "$p2"
~~~

The merge base should be `15e8560` and both trees should match F. F excludes experimental scheduling, Controller BI BMM and PD. [Frozen revisions](data/tp2/revisions.json)

## TP2 benchmark protocol

### Study 01 · joint comparison

Two H100 SXMs on one node. TP2, async depth 2, 512 tokens per scheduler step, 128 sequences, maximum length 4,608, chunked prefill, greedy generation and seed 0. Prefix caching and extensible KV were off. Native used its own graph policy, scheduler and MP implementation. All arms enabled the native JIT warmup switch.

| Run | Service order | Blocks | Usable KV tokens | Windows |
|---|---|---:|---:|---:|
| Main | A, B, C, D, E, F, G1, G2, G3 | 3,072 | 13,919 | 312 |
| Reverse | G3, G2, F, A | 3,072 | 13,919 | 132 |
| Tight KV | A, F, G1, G2, G3 | 1,536 | 6,959 | 45 |

One warmup window per load, then three measured windows per load. Closed-loop warmup used up to one request per active client. The 163 warmups are excluded. Across **18 service starts** there were **11,940 requests**, **293,028 output tokens** and **zero failed requests** during measurement. Shutdown emitted worker cleanup and shared-memory warnings. Each service returned zero. Disk caches were shared. Startup order and JIT activity can affect timings.

- **C1.** Eight requests per window at 128/128, four at 4096/128 and three at 1024/512. Each separate boundary probe had 16 requests with four output tokens.
- **Fixed and variable C8.** Closed loop, 32 requests per window and 16 tokens per response. Fixed inputs had 128 tokens. Variable lengths were 55, 63, 65, 96, 100, 127, 129 and 220.
- **Mixed C8 and Dynamic C64/C128.** Barrier release. Mixed inputs range from 32 to 4,096 tokens with 8–128 outputs. Dynamic requests have 16–40 input tokens and variable output budgets. The active batch changes as requests finish.
- **Arrivals.** Separate overlap, long-first, backlog and staggered waves. The [manifest](data/tp2/requests.csv) preserves offsets, order, budgets and per-prompt hashes. Short requests have at most 256 input tokens. The maximum absolute arrival error observed was 6.14 ms. No formal run observed a preemption increment. Tight KV describes the capacity setting only.

### Study 02 · independent F/G1 retest

| Blocks | Phase | Order | Cases per arm | Measured windows | Requests | Output tokens |
|---:|---|---|---:|---:|---:|---:|
| 3,072 | main | F then G1 | 14 | 84 | 2,064 | 53,826 |
| 3,072 | reverse | G1 then F | 14 | 84 | 2,064 | 53,826 |
| 1,536 | tight | F then G1 | 3 | 18 | 186 | 3,168 |
| 1,536 | tight_reverse | G1 then F | 3 | 18 | 186 | 3,168 |

Both services used the same revisions and arguments as their counterparts in Study 01 for each block budget. The complete request manifest hash matches. Study 02 added six missing G1 workloads at the main budget, including the long prefill, long decode, two dynamic batches and both boundary probes. There were 68 warmups. The four phases above count measured windows only. Maximum observed arrival lag was 4.85 ms. Service readiness took 240.65 seconds for F on the first launch and 71–72 seconds for the next seven launches with a shared disk cache.

Comparisons within Study 02 use each phase's F as the control. The historical native column always uses Study 01 main A for 3,072 blocks and Study 01 tight A for 1,536 blocks, including the retest reverse columns. Holding that anchor fixed avoids changing two variables in an order comparison. Study 01 reverse has its own native service, used in Study 01 reverse tables only.

[Launch plan](data/retest/plan.json) · [Startup](data/retest/startup.csv) · [GPU windows](data/retest/gpu-windows.csv) · [Serving resources](data/comparison/resources.csv)

### Graph and executor settings

RLT used the same 18 decode buckets and 14 PIECEWISE buckets across B–G. The 72-token bucket was present in the control too. D and F selected the [striped MP executor](https://github.com/NEMOyota/vllm-rlt/blob/7d8f5339b3092c14da10ccce09799575cb9fc7ca/docs/serving.md#async-tp-execution). E and F used [Auto](https://github.com/NEMOyota/vllm-rlt/blob/0c4ee3f83557b5af683f3cac7361b336fb691139/docs/cuda-graphs.md#optional-capacity-based-prefill) with five extra FULL capacities, expressed as `[tokens, requests]` pairs.

~~~json
{"rlt_prefill_backend":"auto","rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}
~~~

G1–G3 inherit F. The JIT registry can run without Auto. This H100 comparison measured both additions together. [Startup](data/tp2/startup.csv) · [Capacity](data/tp2/resources.csv) · [Total memory](data/tp2/gpu-memory.csv) · [One-second GPU samples by window](data/tp2/gpu-windows.csv)

## Metrics

The [HTTP client](tools/http_measure.py) timestamped parsed SSE events with token IDs. Output rate divides completed output tokens by the time from first request start to last request finish. TTFT measures time to the first token-bearing event. TPOT divides each request's first-to-last token interval by output count minus one. ITL samples gaps between consecutive single-token events. E2E uses the end of the HTTP stream.

Four requests in Study 01 and nine in Study 02 contained merged events. They were excluded from ITL and early-token timing. They remained in rate, TTFT, TPOT and E2E. The client cannot infer individual device emission times inside one event. Each window uses linear quantile interpolation. The table reports medians of the three window statistics, including window P95s. Tail estimates from small request sets are diagnostic.

For gain over a reference, throughput uses `candidate / reference − 1` and latency uses `1 − candidate / reference`. Native scores use `candidate / native` for throughput and `native / candidate` for latency. A 139.6% latency score corresponds to a 28.4% reduction.

## RFC coverage

[RFC #236 §4.4](https://github.com/InferMatrixLab/vllm-rlt/issues/236) defines a 95% reference per workload for output throughput and for each TTFT and TPOT P50 and P95. [RFC #238](https://github.com/InferMatrixLab/vllm-rlt/issues/238) gives the parallelism context. The table uses **concurrency × request count per measured window**.

| RFC workload | Input / output cap | Requested combinations | What matched here |
|---|---|---|---|
| W1 serial | 128 / 128 | 1 × 8, 1 × 64 | Only 1 × 8 |
| W2 concurrent | 128 / 128 | 32 × 64 | None. Fixed C8 uses 8 × 32 and 16 output tokens. |
| W3 long prefill | 4096 / 128 | 1 × 8, 1 × 64, 4 × 8, 16 × 32 | None. The local `W3` case is 1 × 4. |
| W4 long prefill | 4096 / 128 | 32 × 64 | None |
| W5 long generation | 1024 / 512 | 8 × 32, 8 × 64 | None. The local `Decode` case is 1 × 3. |
| W6 ShareGPT | variable / 512 | 8 × 64, 8 × 256 | None. Variable C8 uses synthetic prompts. |
| W7 same corpus | variable / 512 | 32 × 64, 32 × 256 | None |

The local **40** are five measures on each of eight serving cases. The reversed **25** cover C1 128/128, fixed C8, variable C8, Mixed C8 and Dynamic C128. W1–W5 ignore EOS in the RFC. W6 and W7 allow EOS. Dynamic C64 and C128 describe changing active batch width under fixed three-pass execution. They do not exercise adaptive depth. The 65/4 and 72/4 probes and four controlled arrival patterns have their own tables. They never enter the counts above.

## Output comparisons

Each pair uses the same phase, workload, repetition and input order. A difference means at least one generated token differed in the full sequence.

| Main comparison | Different / paired | Dynamic C64 | Dynamic C128 | Other |
|---|---:|---:|---:|---:|
| C vs B | 47 / 933 | 15 | 32 | 0 |
| D vs C | 46 / 933 | 15 | 31 | 0 |
| E vs C | 50 / 933 | 21 | 29 | 0 |
| C vs A | 42 / 933 | 16 | 26 | 0 |
| D vs A | 50 / 933 | 19 | 31 | 0 |
| E vs A | 46 / 933 | 21 | 25 | 0 |
| F vs A | 49 / 1,032 | 19 | 29 | 1 long-first |

F included the additional arrival scenarios. Across all non-native arms versus the corresponding native service, **410 / 9,996** pairs differed, with 315 / 7,167 in main, 95 / 2,457 in reverse and 0 / 372 in tight KV. Native's own three main windows differed in 26 / 384 pairwise comparisons on C128 and 18 / 192 on C64. These observations leave scheduling geometry and numerical sensitivity open. An aligned-history replay would be required to attribute the first divergence. No task-accuracy benchmark or universal bitwise equivalence is claimed.

[Per-round pairs](data/tp2/sequences.csv) · [Aggregates](data/tp2/token-audit.csv) · [Within-service repeats](data/tp2/repeats.csv)

In Study 02 there were 92 differences out of 2,250 F/G1 pairs. Each pair matches the phase, repetition and input ordinal. The [F/G1 sequence audit](data/retest/generation-paired.csv) has different controls from Study 01. The [restart comparison](data/retest/generation-restart.csv) pairs F with F and G1 with G1. See [generation limitations](LIMITATIONS.md#4-what-the-studies-do-not-establish).

## Other hardware checks

**PR1 on H100 TP4.** A separate study used three loads, four arms, 36 formal windows, 2,400 requests and 50,052 output tokens. Sparse and dense controls used identical PIECEWISE buckets. Sparse decode captured powers of two from 1 through 128. Dense captured every width. The TP4 services had 7,930 effective KV tokens. The same archive includes an earlier 18-window TP2 comparison with 55 graphs per rank. Those data stay separate. For example, that earlier TP2 candidate ranged from 775 to 2,308 tok/s on Dynamic C128.

The [rank and lifecycle checks](data/padding/correctness.json) cover sync and async, geometry-matched generation, an incomplete rank inventory, a local veto, two natural preemptions, cancellation with a pending sampling receipt and a TP2 async check. The partial inventory caused 40 common eager fallbacks. The veto made all 115 groups eager. Neither test deliberately creates mismatched collectives. DP2, multi-node operation and real NCCL failure recovery remain unverified. [Commands](data/padding/commands.json) · [Earlier TP2 comparison](data/padding/tp2-comparison.csv) · [TP4 comparison](data/padding/tp4-comparison.csv)

**RTX 3080 20 GB.** TP2 comparisons used matched GPU pairs, 1,024 blocks and 256-token chunks. Across ten starts, each load had one warmup and three measured windows. Rows with round −1 are warmups. There were 150 measured windows, 570 requests, 11,340 outputs and zero request failures. Four TP2 routing checks agreed over 75 requests and 540 token positions each. Additional TP4 integration was checked separately. These tests do not resolve a historical Sync logprob difference on a different tree.

[Rank checks](data/rtx3080/correctness.json) · [Token audit](data/rtx3080/tokens.json) · [Medians](data/rtx3080/medians.csv) · [Windows](data/rtx3080/windows.csv) · [Graph memory and JIT](data/rtx3080/resources.csv)

## CPU regression

The [GitHub CPU job for #257](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50521614304/job/155888032295) failed during Looped Qwen test collection. Both upstream and PR1 reproduce the missing torchvision import with Transformers 5.24.1. Adding the matching CPU torchvision wheel lets collection proceed. One CPU-only fixture still queries the CUDA capture API. The [test](https://github.com/InferMatrixLab/vllm-rlt/blob/7a4070d43eb2a33b59989cc3f2e19ed1438bb411/tests/plugin/test_looped_qwen35.py#L1099-L1124) already simulates the capturing branch.

The last column uses a **separate local CI control**. It supplied torchvision 0.29.0+cpu with torch 2.14.0+cpu and mocked the non-capturing branch as false in the same test. No production code changed. All full runs skipped 201 tests. The CI control is outside the three feature heads.

| Tree | Original CPU run with torchvision | Local CI control |
|---|---|---|
| B | 666 passed, 1 failed | [667 passed](data/ci/base-cifix.txt) |
| C | 724 passed, 1 failed | [725 passed](data/ci/p1-cifix.txt) |
| D | 795 passed, 1 failed | [796 passed](data/ci/p2-cifix.txt) |
| E | 823 passed, 1 failed | [824 passed](data/ci/p3-cifix.txt) |
| F | 894 passed, 1 failed | [895 passed](data/ci/combo-cifix.txt) |

The original failing test passed separately with CUDA available. The unmodified F tree also passed [308 targeted CPU checks](data/targeted-cpu.log). Local control results do not represent a successful GitHub rerun. [Original counts](data/rtx3080/cpu.json) · [Collection error](data/ci/p1-novision.txt) · [Second failure](data/ci/p1-tv-only.txt)

## Reproduction

Use a checkout of this evidence branch. The verifier needs only standard Python and does not start a server.

~~~bash
python3 tools/verify.py
python3 tools/compare.py
python3 tools/detail.py
python3 tools/studies.py
python3 tools/render.py
python3 tools/command.py C --model /path/to/inkling-mini-varloop --port 8000
~~~

The last command prints archived arguments for any main arm A through G3, replacing only the model path and port. Use the matching source revision and vLLM build in a prepared environment. For the unmodified combined tree, run the targeted CPU set in the corresponding source checkout with the CPU dependencies installed.

~~~bash
CUDA_VISIBLE_DEVICES="" VLLM_PLUGINS="" VLLM_TARGET_DEVICE=cpu OMP_NUM_THREADS=1 \
  python -m pytest -q tests/plugin/{test_cuda_graph_execution,test_cuda_graph_metadata,test_ouro_graph_inputs,test_ouro_packed_decode,test_core_continuation,test_mp_loop_step,test_span_serialization,test_inkling_attention_warmup,test_prefill_capacity}.py
~~~

For PNG export use `python3 tools/render.py --png` and `python3 tools/studies.py --png` with Playwright and Chromium. Add `--zh-dir /tmp/inkling-zh` to the second command to export Chinese plates. The standard-library checks use the published CSVs and validate input hashes, request counts, startup arguments, coverage, and the queue cohorts. The offline archive check is separate.

With access to both private result archives, run `python3 tools/recheck_events.py JOINT.tgz PAIR.tgz` with the Python requests package installed. It reads the archives without extracting files, checks SHA-256, recomputes rates, latency percentiles, early-token times and cohort eligibility using the original event reader, and writes the redacted timing CSV. All **693 windows** passed this check. The public subset does not include the raw model outputs.

| Archive | SHA-256 |
|---|---|
| Study 01 · tp-series-result.tgz | `b20a1606b57c4ae67dd9786f5f3514320cabfac826ed6ca3bcb7e81a930664a0` |
| Study 02 · tp-series-result.tgz | `76614b51bc8751cf7649fc003895b52c41deb8bb9a48fcd03faa8440553f3058` |

The public data include original window statistics, derived comparisons, launch arguments, shape and arrival manifests, input fingerprints and selected check outputs. Prompt contents, generated text, model files, host identifiers and private machine logs are omitted. Exact token replay requires the archived input set. The verifier checks manifest alignment and recorded pair counts, without recomputing generation from model weights.

The [contributor review guidance](https://github.com/InferMatrixLab/vllm-rlt/blob/7a4070d43eb2a33b59989cc3f2e19ed1438bb411/.agents/skills/vllm-rlt-review-pr/references/ab-evidence.md#single-request-profiling-analysis) requires paired timelines for C1 speed attribution. This evidence contains unprofiled measurements. It cannot isolate GPU idle time, individual RPC savings, kernel warmup cost or steady-state causation.

[Return to the performance wiki](README.md)

## Earlier evidence

The [previous #257 head](https://github.com/NEMOyota/vllm-rlt/commit/c30405eb941997478667a1fa129be2f276a9e780), the [original sparse and dense study](https://github.com/NEMOyota/vllm-rlt/tree/0b9123a29360f1f52e6f5515a99a5bec3d6efe23/experiments/pr257-tp-padding), [RTX 3080 Phase B](https://github.com/NEMOyota/vllm-rlt/tree/ae8a2040e9ef27668c54003eda5dc3d5fc419c5a/experiments/rtx3080-phase-b) and [historical lifecycle tests](https://github.com/NEMOyota/vllm-rlt/tree/c1427a2098ef0d7ee5522af9398bea715c86ab38/experiments/pr257-final) document earlier implementations. The measurements above use the revisions in this archive. No results were pooled across versions.
