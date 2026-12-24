# Three questions from the draft

[Implementation map](261-REVIEW.md) · [Recorded verdicts](correctness.json) · [Repeat the checks](REPRODUCE.md)

## W5, round 1

**I can reproduce the client failure mode. I cannot identify the original exception class from the saved string.** I kept F's W5 C8 × 64 window at **63/64** and excluded this case from every three-round F comparison. The next two rounds both completed 64/64.

1. Request `j=8` was next after the first eight active requests. It spent 5,582.95 ms in the client queue, started 0.062 ms after request 0 finished and failed 2.845 ms later. Its token and event lists were empty. The client recorded no P return and never submitted a stream to D. The fastest successful P response in that window took 72.33 ms. Request 9 started 2.897 ms after request 8 and succeeded.
2. P and D each added 63 successful requests, and D recorded 63 READs. Across this service run, including its warmups, each application counted 1,253 successful HTTP responses for 1,254 client offers, with no non-2xx increase. I found no server-side rejection, transfer failure or orphan tied to this request. The servers did not retain per-request access lines. The client stored `str(exc)` as the empty string.
3. The [original pool](replay/shared/scripts/measure.py#L485-L490) and [vLLM](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/envs.py#L1168-L1169) both use a five-second keepalive default. At checkout time the last three P responses were about 5,032, 4,997 and 4,975 ms old. Those ages place a reused connection near expiry. They do not identify the exact socket.

[Original window, line 24](checks/w5/one-F-line24.jsonl.gz) · [Indexed failure](raw/failures.csv) · [Per-request accounting](raw/requests.csv) · [Client timestamps, counters and service excerpts](checks/w5/w5.json) · [Archive extractor](diagnostics/w5_archive.py)

### A control that fails before the server sees request 8

I used HTTPX 0.29.0, two local Uvicorn servers and the trusted proxy with the same 64 prompts, C8 and first-wave P response spacing. The servers returned synthetic tokens. I only delayed the client between checking out a connection and sending request 8's headers. No model or NIXL agent participated.

| Client idle expiry | Added pause | Completed | P application | D application |
|---|---:|---:|---:|---:|
| 5 s | 0 ms | 64/64 | 64 | 64 |
| 5 s | 12 ms | 63/64 | 63 | 63 |
| 2 s | 12 ms | 64/64 | 64 | 64 |

The 12 ms control produced `httpx.ReadError('')` from a broken pipe. Neither application saw request 8. A separate single-connection test crossed the same boundary three times, with three failures at 5 s and three successes at 2 s. I then ran the repository's example client against the loopback servers with a 120 ms pause. The previous version wrote two of four expected rows. The final version wrote four. [The change](https://github.com/NEMOyota/vllm-rlt/blob/df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba/examples/inkling_pd/bench.py#L36-L42) shortens idle expiry without increasing concurrency or retrying a POST.

[64-request control](checks/w5/C8.json) · [Single connection](checks/w5/keepalive.json) · [Example before](checks/w5/bench-before.json) / [after](checks/w5/bench-after.json) · [Regression before](checks/w5/bench-before-test.log) / [after](checks/w5/bench-after-test.log)

The most likely boundary is the client connection pool or HTTP transport, before P completed a request. This is distinct from the [Unicode framing failures](raw/records/attempts/prior-client-failures.csv), which all delivered the first token. The historical measurement client stays frozen. A [separate diagnostic](qualification/flows.py) logs exception chains, per-leg request IDs, connection operations and ASGI entry/return so a future failure can be assigned to a specific leg.

## Cancellation during a READ

**Both paths passed on real NIXL host memory. The historical H100 run still lacks both post-abort device polls.** I require an actual `PROC` poll that starts after scheduler acceptance on the same handle, followed by `DONE`, handle release and receipt before the destination is freed. An early poll that returns late, a delayed completion or a client close alone does not qualify.

The [direct run](checks/read/read-cancel-final-direct.json) drives the PR scheduler. The [instrumented run](checks/read/read-cancel-final.json) also exercises the observers intended for the H100 test. The control plane runs the pinned scheduler, allocator and vLLM pull [completion and notification methods](diagnostics/poll_drivers.py). I use a small two-group test layout and synthetic model receipts. The HTTP case opens a real stream on loopback and disconnects through vLLM's cancellation helper and `AsyncLLM`. A test bridge replaces engine IPC. A separate, GPU-disabled helper runs two NIXL 1.5.2 processes with DRAM regions over UCX/TCP. It suspends only its own source process until the post-accept poll, then releases it. [Source gate](diagnostics/dram_peer.py) · [Scheduler and HTTP test](diagnostics/test_read_cancel.py)

| Trigger | Poll after acceptance | Canceled pages reused by successor | Evidence |
|---|---|---|---|
| Scheduler abort | `PROC` then `DONE` | 5, 6 | [Timeline](checks/read/scheduler-events.json) · [Verdict](checks/read/scheduler-result.json) |
| HTTP disconnect | `PROC` then `DONE` | 9, 10 | [Timeline](checks/read/http-events.json) · [Verdict](checks/read/http-result.json) |

For each trigger, the target and sibling shared a transfer dispatch and owned disjoint destination pages. The canceled request never entered decode. The sibling and successor completed without restarting either scheduler or the worker. I checked 12 written and 84 untouched pages, then 8 written and 88 untouched pages for the successor. Each pool returned to 35 free blocks, each of 12 request-side releases happened once across both triggers, and no handle remained outstanding. The helper gates progress to establish order. Its timings have no serving-performance interpretation.

[Original H100 attempt](raw/attempt-lifetime/lifetime.json) caught an overlap but the old trigger also affected the successor. The [corrected H100 run](raw/lifetime/cases.csv) passed six checks including timeout, setup failure, active decode cancellation and reuse. All seven successors finished and the [pending count](raw/lifetime/lifetime.json) returned to zero. Three scheduler probes and one HTTP probe missed a post-accept `PROC`. The 12 warmup ownership warnings were [replayed on the CPU allocator](raw/lifetime/allocator-replay.json). All 12 corresponded to sliding-window releases before reuse in that replay.

## First output differences

I checked all 83 stable F/S and G/A contrasts against [1,230 generated sequences](checks/stable-outputs.json.gz) from the same prompt indices across five arms and three rounds. The two comparisons share one index, so there are 82 unique inputs. Each contrast requires both sides to repeat their respective full output in all three rounds. I only compared the next token on another arm when its entire preceding output matched. [Cross-arm CSV](checks/cross-arm.csv) · [Counts](checks/cross-arm.json) · [Extraction](diagnostics/collect_stable.py) · [Computation](diagnostics/cross_arm.py)

| Stable pair | Case and index | First difference, zero-based | Native PD, three rounds | RLT PD, three rounds | Two colocated RLT replicas, one ID per round |
|---|---|---:|---|---|---|
| F/S | W3 C16 × 32, 20 | 1 | 89 each | 282 each | 89, 89, 89 |
| F/S | W2 C32 × 64, 31 | 9 | 25 each | 149884 each | 25, 149884, 149884 |
| G/A | W3 C16 × 32, 8 | 2 | 315 each | 266 each | 315, 315, 315 |

In the W2 example both choices occurred on H, which has no KV connector. H produced both choices after the same prefix for **3 of 17 F/S** contrasts and **12 of 66 G/A** contrasts. Three G/A contrasts had no matching H prefix. The W3 examples deserve closer attention because H consistently chose the native token. All three disagreements start after the token sampled on P. A matching token history alone does not establish equal logits or equal physical row layout.

The [separate H100 controls](raw/guards/matched-summary.json) compared 64 output positions per pair. Local versus split RLT agreed on all top-1 choices, with identical full-logit hashes on 64/64 exact and 40/64 padded positions. Native local versus split also agreed on all top-1 choices but matched 8/64 hashes on each grid. S versus F matched 64/64 hashes. These controls cover different inputs. The [position ledger](raw/guards/matched-positions.csv) also includes nine nonfinal chunk calls per pair, which I exclude from the 64 output positions.

**Attribution still needs a matched device run.** The timed requests did not save raw logits or physical step traces. I cannot reconstruct their concurrent layouts from arrival timestamps. The [three frozen histories](qualification/samples.json) drive local and split replays under both implementations. The [worker probe](qualification/hooks.py) saves full logits before forcing each common token and leaves the disputed token free. The [comparator](qualification/quality.py) requires identical histories, row maps, block tables, write slots, shape and positions across implementations for the corresponding leg, plus an RLT P/D state audit. For independent local and split allocators it records physical ID changes separately. The run is isolated at C1. A changed first conflict, unreproduced token pair or unmatched layout blocks attribution.

A state or guard failure points to the handoff and needs investigation first. If both choices recur without PD at matched geometry, inspect the operators and top-two margin before assigning a BF16 cause. An isolated C1 match still leaves open whether the original C16/C32 shape changed a reduction. [Run the probes](REPRODUCE.md#targeted-device-checks)
