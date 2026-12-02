# Capture settings and version mapping

| Evidence | Before and after | Scope, device and collection |
| --- | --- | --- |
| Earlier W1 cache control | OFF / MISS / HIT, all on legacy SDPA. Capture `8fed208`, offline export `6e253f6` | 910B3, one warmed target per arm. CPU + NPU, torch_npu Level1, shapes on, memory and stacks off, data simplification off. |
| W1 single-request FIA comparison | A_HIT restored the `deb103d` guard at the bench boundary. B_HIT used the route added in `4590d41`. Both measured at `16676c4`. | Card 0 on each server. One shape-enabled Level1 trace per HIT arm. Full warm-donor, warm target and primer before capture. Capture began at target submission and ended at the first visible token. The request retained its 128-token output reservation and was then aborted. |
| Clean single-request FIA timings | Same HIT comparison and checkout | Four HIT pairs per workload and chip. Full 128-token generation. These runs supply the W1/W3 TTFT percentages. W1 had a change in process speed in round 1 across the OFF controls. The HIT arms were consecutive within each round. |
| Phase 2 timing and mechanism audit | A upstream `4821d47` OFF, B candidate `7bf4733` OFF, C candidate empty-cache MISS, D candidate primed HIT. Harness `adbb3c3`. | W1 card 0 and W3 card 2 on B3/B4. One process per arm. Two unprofiled timing rounds per workload, ABCD then DCBA. One separate audit per arm wrapped model submissions in stream events and a host timer. D's short primer ran before the timed target. |

All comparisons here used Ouro-1.4B in native BF16, greedy, four loops, seed 797543261, HF32 off and one resident request. W1 used 128 input/128 output, a 96-token shared prefix and 128 physical KV blocks. W3 used 4,096/128, a 3,072-token shared prefix and 2,112 blocks. Block size was 16, prefill chunk limit 256, and the step budgets were 128/256 for W1/W3. The Phase 2 manifests record CANN 9.0.0, PyTorch 2.9.0+cpu, torch_npu 2.9.0.post2 and the weight/config digests. The isolated FIA report records CANN 9.0.0 and physical card 0. Its original per-host environment and invocation JSONs are unavailable in this archive. [Device manifests and checkpoint](../../manifests/environment.md) · [Historical FIA contract](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_single_fia_ab.md) · [Phase 2 order](https://github.com/NEMOyota/vllm-rlt/blob/adbb3c3702eb2cfcd9038ce844864579a9c8bd56/benchmarks/ascend_phase2/plan.py#L71-L80)

The historical FIA entry points below identify how to interpret the exports. Paths are placeholders from the benchmark recipe.

```sh
python -m benchmarks.ascend_single_fia_ab bench --checkpoint "$MODEL" --out "$OUT/bench"
python -m benchmarks.ascend_single_fia_ab profile --checkpoint "$MODEL" --bench "$OUT/bench" --out "$OUT/profile"
python -m benchmarks.ascend_single_fia_ab audit --capture "$OUT/profile" --out "$OUT/audit"
```

The capture checked target and donor digests and the first visible ID against clean runs. The legacy W1 study used `benchmarks.ascend_w1_ttft` and retried the offline exporter. Both W1 harnesses captured via the torch_npu profiler. An msprof-compatible export alone does not identify the capture preset. [W1 flags and stop point](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_w1_ttft.py#L72-L130) · [Matching against clean samples](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_single_fia_ab.py#L412-L435) · [Earlier export revision](https://github.com/NEMOyota/vllm-rlt/blob/6e253f64d5462edf9a5285797b43e6ddfc875188/benchmarks/ascend_w1_ttft.py)

## Community review criteria

| Community evidence | What this archive supports |
| --- | --- |
| Ops-only, CPU + device with shapes, memory and stacks off | No verified matched whole-request exports. The recovered W1 operator reports used shapes on. |
| Full, CPU + device with shapes, memory and stacks on | No verified matched exports or allocation/stack histories. The separate operator copy probe enabled memory and shapes for a bounded FIA call. |
| Same-scale before/after timeline with equivalent CPU, runtime and NPU tracks through prefill and decode | Whole-request application token timelines are available on both chips. The first-token FIA window and the older OFF/MISS launch zoom have narrower scopes. Raw whole-request event tracks and a phase-aligned hardware screenshot are missing. |
| Clean speed comparison and source attribution | Four isolated W1 HIT pairs per chip. For final Phase 2 W1/W3 the original design provided two rounds per chip, below the performance guide's usual three repetitions. All rounds are retained. |
| Execution version | Phase 2 measured the candidate at `7bf4733`. Its runtime tree matches PR head `145e71f`. The isolated HIT profiler used `16676c4`. Its Ascend attention kernel file has the same Git blob at the final head, `03174de66cd394c90b16add042d02f1fe78b4d54`. |

[Community profiler definitions](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/.agents/skills/rlt-perf-opt/SKILL.md#L71-L98) · [Single-request A/B review requirements](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/.agents/skills/vllm-rlt-review-pr/references/ab-evidence.md#L60-L87) · [Bounded copy-probe settings](https://github.com/NEMOyota/vllm-rlt/blob/16676c4e1416378fd4d005ee802c90b0d07db089/benchmarks/ascend_paged_prefill_probe.py#L221-L232) · [Git trees](../../manifests/revisions.md)
