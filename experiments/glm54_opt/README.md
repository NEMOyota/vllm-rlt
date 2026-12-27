# GLM-5.4 Ascend experiments

Each topic has its own `wip/glm54-opt-<topic>` branch in
`NEMOyota/vllm-rlt`. The [manifest](pins.json) pins the exact source used
by this harness. All topics descend from #315 at `ff603f6`. The prepared and
anchor checks isolate successive changes. Other topics share the retained-stage
base `e9c9c0e`. Continuation includes short prefill. Depth includes drafting.
These are independent experiments. Do not merge all branches together.
The common scheduler directory stays unchanged. Optional schedulers are
subclasses selected only in the corresponding experiments.

| Priority | Topic and pinned source | Scope | Focused / full CPU passes | What the test exercises |
| --- | --- | --- | --- | --- |
| P0 | [prepared](https://github.com/NEMOyota/vllm-rlt/tree/d97823eadf157e73ed070a9c08adb11c2f4d07bc) | Worker | 7 / 1226 | Promote matching lookahead inputs as in #310. Read builds, hits and promotions. |
| P0 | [anchors](https://github.com/NEMOyota/vllm-rlt/tree/c11742c2125f4874f4e7de233c4924b1eb559af9) | Tensor | 17 / 1238 | Save and restore independent Top-K rows. Poison all seven buffers. Compare retained and split state. |
| P0 | [prefill](https://github.com/NEMOyota/vllm-rlt/tree/62f0b7d7fce9ba4e091e5904633e6534cfe50b78) | TP8 | 14 / 1249 | Check fresh 64/128/256-token buckets, padded inputs and the 257-token fallback. |
| P0 | [decode](https://github.com/NEMOyota/vllm-rlt/tree/99996b31700e6b6d4d0329ddb6b576f4371ec141) | TP8 | 13 / 1246 | Measure live widths. Minimize padded rows for the next capture with a fixed bucket count. |
| P1 | [continuation](https://github.com/NEMOyota/vllm-rlt/tree/be7a5f1cb832dde5ba74097a390c1637be3baede) | TP8 | 24 / 1258 | Capture a 2048-token first chunk and an exact 2048-token continuation at offset 2048. Other suffixes fall back. |
| P1 | [chunk](https://github.com/NEMOyota/vllm-rlt/tree/b60b2466bc7bd45ea4a025822d2422bcd62273b4) | TP8 | 5 / 1241 | Page-aligned fresh prefill admission under decode pressure. Inspect the physical chunk histogram. |
| P1 | [hidden](https://github.com/NEMOyota/vllm-rlt/tree/5a692c41697f7a2b7022b09f57010e8db9335576) | TP8 | 7 / 1241 | Link dense hidden outputs on stable decode batches. Count actual consumer copies and check eviction separately. |
| P1 | [prefix](https://github.com/NEMOyota/vllm-rlt/tree/5e96c160a5715faaf04b98165ff55b5afbff08e8) | TP8 | 15 / 1249 | Use both hybrid groups with delayed publication. Check cold, partial-tail hit, different salt and repeat. |
| P1 | [cdb](https://github.com/NEMOyota/vllm-rlt/tree/769fd3d6e46d733f437b5f63b6931407e2b8fc93) | Tensor | 12 / 1248 | Pair two ready cohorts. Separate attention contexts and shared MLP dispatch. No live queue pairing. |
| P2 | [moe](https://github.com/NEMOyota/vllm-rlt/tree/9393308d3610087211088d12ac595bfc3e781063) | TP8 | 6 / 1242 | Use native shared-expert multistream overlap. Check effective runner settings. Concurrent execution requires a separate profile. |
| P2 | [kv](https://github.com/NEMOyota/vllm-rlt/tree/be890a41910cad013b9fb2541293febc875be814) | TP8 | 13 / 1249 | Enable full-input fit checks and optional minimum profiled headroom. Compare 8 and 32 long prompts. |
| P2 | [draft](https://github.com/NEMOyota/vllm-rlt/tree/541af114bc7191813968f5970d1f17e761d5938b) | TP8 probe | 26 / 1262 | Use gated Core 0, Coda and LM head for a shallow proposal. Verify greedy tokens with independent batched prefixes. |
| P3 | [depth](https://github.com/NEMOyota/vllm-rlt/tree/15080df1cecb97b4e5a43f0b4e2f2a9545a394f7) | TP8 probe | 20 / 1279 | Route by the shallow top-two logprob gap with forced deep refresh and private prefix reconstruction. |
| P3 | [pd](https://github.com/NEMOyota/vllm-rlt/tree/ab34263f35a3f6e5add35214fc5f667c8df428b4) | Transport | 20 / 1256 | Pair ranks and copy live full, indexer and window rows. Synthetic transfer only. No model serving. |

Each full CPU run also skipped 247 tests. The focused selections overlap.
CPU checks exercise contracts, real scheduler/allocator paths, synthetic
tensor programs and Gloo transport. They do not establish W4A8 correctness,
Ascend performance, 14-workload qualification or dual-node service readiness.

## Get the tests

```bash
git clone --branch wip/glm54-opt-tests https://github.com/NEMOyota/vllm-rlt.git glm54-opt
cd glm54-opt
python3 -m experiments.glm54_opt.run list
```

Run commands from this directory. A normal clone obtains the branches together.
With a single-branch clone the launcher fetches a missing pin from origin on
the host. Each test exports a clean source archive into a fresh workspace.
It never switches your active checkout. The container needs no network.

## CPU

Use the Python and vLLM CPU environment in
[the project's CPU workflow](../../.github/workflows/cpu-tests.yml) with
vLLM `v0.35.0rc0` on PYTHONPATH. The launcher installs nothing.

```bash
python3 -m experiments.glm54_opt.run cpu prepared anchors prefill decode
python3 -m experiments.glm54_opt.run cpu
```

The second command selects all topics. Check `WORK/summary.json` and each
topic's `case.log`. An incomplete topic does not stop the next topic.
`pd` starts two local CPU processes. The 2-, 4- and 16-process Gloo checks
covered the six boundaries in the transport recipe.

## One Ascend experiment per invocation

Use an existing idle 8 × 910B3 container with the GLM-5.4 Ascend image and
a writable bind mount. The mount must be specified exactly as Docker reports
it. Set the four variables below to local values. The checkpoint path is
inside the container. `--exclusive` means you have reserved all eight cards.
The host checks the driver process table, health and local listeners on
8078 and 18123. The command never manages services, drivers or weights.

```bash
python3 -m experiments.glm54_opt.run prepare prefill
python3 -m experiments.glm54_opt.run npu prefill --exclusive \
  --container "$CONTAINER" --mount "$HOST_MOUNT" "$CONTAINER_MOUNT" \
  --model "$CONTAINER_MODEL"
```

`prepare` only exports code and resolved options. `npu` prepares a fresh run,
executes inside the existing container and checks release. The engine loads
once for all points of that arm. Each model-backed arm uses TP8/EP8/DP1,
async scheduling, FULL_DECODE_ONLY, INT8 KV and automatic block capacity.
The synthetic prompts test dispatch and reuse. Draft and depth instead
use a fixed arithmetic chat prompt with 16 output tokens and two full-depth
controls. No ShareGPT file or production endpoint is needed.

* Replace `prefill` with one topic from the table. Add `--control` to run
  the disabled arm for prefill, continuation, chunk, hidden, prefix, moe or
  kv. Run arms sequentially. Use the same model and image.
* For decode, run once with default sizes. Read
  `runtime.plan.compilation_config.decode_cudagraph_capture_request_sizes`
  in `feedback.json`. To evaluate the suggested plan, pass its integers after
  `--sizes` on a new launch. Sizes must be ascending and end at 32.
* For KV, compare admission alone first. A separate active run can add
  `--headroom-mib` based on measured memory pressure. Zero preserves the
  native memory budget.
* Anchors and CDB use one NPU with synthetic tensors. PD uses a local
  four-pair HCCL topology. For two hosts follow the
  [pinned transport recipe](https://github.com/NEMOyota/vllm-rlt/blob/ab34263f35a3f6e5add35214fc5f667c8df428b4/docs/recipes/glm54-ascend.md#experimental-paired-kv-transport)
  from the PD checkout. These three tests need no model path.
* MoE uses the backend switch. `confirmed` proves configuration only.
  Export a separate clipped msprof task CSV locally and run
  `python3 -m benchmarks.glm_moe_overlap TASK.csv` from the exported MoE
  `src` directory. Keep raw profiles and logs on the experiment host.

## Evidence

The command prints the fresh WORK directory. `engine.log`, `heartbeat.jsonl`,
per-point files and rank snapshots stay local. Review and share only
`feedback.json` and `host.json`. Times are milliseconds. TTFT and TPOT arrays
hold P50 and P95. `COLLECTED` means the requests completed. Separately inspect
`evidence`, `notes`, the eight rank IDs and `release`. Missing observations
stay visible. A divergent repeat is recorded without aborting later cases.
An engine failure or an unsafe host blocks further device work. The launcher
does not kill unrelated processes.

For A/B comparisons, pass the disabled run and enabled run directories. For
decode pass the original and recalibrated directories in that order.

```bash
python3 -m experiments.glm54_opt.compare "$CONTROL_WORK" "$ACTIVE_WORK"
```

Throughput is active / control. TTFT speedup is control / active. Check
`same_output` separately. Unmatched work, runtime or KV capacity suppresses
ratios. Matching model config and index hashes do not attest all weight
contents. Use these short runs for diagnosis. Formal comparisons still
require identical workloads, warmups, repeats and numerical controls.
