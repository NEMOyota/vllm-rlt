# EXP02 · Stage 285 causal diagnosis

**结论：Stage 285 的首差发生在 Prelude 第 0 层的 TP AllReduce。** 四个 rank 输入归约的 O 投影逐位相同。物理宽度 5→8 后，五个真实请求合计 11,520 个 BF16 值中有 1,367 个改变。八个真实请求与五真三补在相同宽度下，36 个采集点全部逐位一致，真实写入范围之外的缓存变化为 0 字节。

把同一份输入交给原生 PyNCCL，可以逐位复现两种宽度在模型内的结果。#257 之前的上游也观察到同样的差异。此次受控实验证明了归约阶段对消息长度的数值敏感性。结论限于四张 RTX 3080、同步调度、168 个 KV 块、上述五个请求的这一处首差。历史自由生成的 token 分歧继续记为严格验收失败。

**The first differing measured output is the BF16 TP all-reduce in Prelude layer 0.** The four rank-local O-projection outputs entering it were bitwise identical for the five targets. Increasing the collective from 5 to 8 physical rows changed 1,367 of the 11,520 returned target values on each rank. Eight real rows and five real plus three padding rows produced identical results at all 36 measured points on all four ranks. These results concern this TP4 Sync/168-block case on four PCIe RTX 3080s.

## Reproducing the historical failure

The historical NPZs are observations, not restartable checkpoints. The B/C archive contained 2,016 matching arrays per rank at stages 280–284. At stage 285, 43 arrays per rank matched and 112 differed. The fresh historical-wave reconstruction reproduced 100/100 recorded layer-0 current-state slices per arm (4 ranks × 5 requests × KV plus 4 Short Conv streams). The original FP32 archive contains values exported from the BF16 caches; comparison after exact BF16→FP32 conversion retained all recorded values.

The baseline was frozen at the actual graph-manager entry, immediately before processing token position 64. The five embeddings, positions and valid prior state for all 96 logical cache owners on each rank were checked separately. Sliding caches include their valid window and full caches the complete contributing prefix. Each trial had an independent process and original model weights. Unread pages, dummy rows and physical address numbers are not part of logical-state equivalence. Physical storage, dtype, strides, offsets, block tables, mappings, RNG and the modeled stage inputs are retained in the raw snapshot. The full scheduler process and graph allocator are not serialized checkpoints.

## Three-arm result

| Comparison | First differing measurement | Layer-0 reduced attention output, per rank |
| --- | --- | --- |
| Exact 5 / Exact 8 | TP all-reduce | 1,367 / 11,520 BF16 values differ |
| Exact 5 / Padded 8 | Same TP all-reduce | Same differing values and locations |
| Exact 8 / Padded 8 | All 36 measured tensors equal for all five targets | 0 / 11,520 |

Exact 8 used three genuine separately admitted controls at position 3 (length 4). The targets stayed in rows 0–4, position 64, length 65. After adding controls, the R2 timeline has one extra earlier scheduling operation. The alignment key is the same five logical requests, position and Prelude visit. Controls have a distinct context distribution, the maximum remains 65. The R0 valid target histories were installed using each runtime's actual page tables. Writable target and control pages were checked for disjointness before the copy. Rejected controls that displaced target 4 or gave width 7 are excluded. See the launch and snapshot records for each attempt. Dense/sparse graph inventories differ; actual graph replay was witnessed without eager fallback.

## First divergence and propagation

The embeddings, three normalization inputs to the QKV projection, split Q/R/gate/sinks/K/V, decoded Q and observed relative-logit slice, joined attention output and rank-local O projections matched. The pinned vLLM path in `vllm/models/inkling2/nvidia/loop.py` calls `tensor_model_parallel_all_reduce(attn_partial)` before `attn_sconv.conv_mix`. The first input to that conv is already different. All four ranks gave the same counts, respectively 0, 133, 288, 405 and 541 for requests 0 through 4. For request 1, max absolute error was 0.001953125. Across the five requests it was 0.00390625. Maximum observed differences downstream were 0.015625 at conv2 output, 0.0234375 at MLP output and 0.03125 at both conv3 output and the layer-0 residual. Per-row FP64 metrics and locations are in `operator_comparison.csv`.

The historical fixed-token wave at the following Coda (stage 289, position 64) has full logits. The greedy token matched for all 5 requests on every rank. The largest logit difference was 1.8269449472. Scores, top-5 and margins are in `historical-logits.json`. The historical free-generation divergence in request 0 at output index 68 belongs to a separate run. This bounded experiment establishes the first numerical divergence, not every later causal step up to that token.

## Independent operator replay

Without loading the model, scheduler or RLT, the four recorded partials were passed to the pinned vLLM PyNcclCommunicator. Default NCCL 2.30.7 reproduced the observed real-request outputs of both model executions bit for bit in eager mode and inside a CUDA Graph, on all four ranks. Both modes were repeated three times. Zeroing the extra three rows at width 8 changed zero target elements. The five target partials are identical across widths, including their single common FP64 sum. The BF16 reductions at widths 5 and 8 differed from the nearest-BF16 FP64 result in 3,913 and 3,863 elements respectively.

NCCL reported Ring/LL at both sizes, one active channel at 23,040 bytes and two at 36,864 bytes. In an independent counterfactual limiting NCCL to one channel at both sizes, the width effect persisted (3,243 differing target elements). Channel count alone does not explain the effect or provide a fix. The observed scope is size-dependent numerical behavior of the NCCL BF16 reduction; the exact internal addition order was not instrumented.

## State isolation, limits and PR consequence

Padded rows had zero query length, zero sequence length, padding mask true and slot -1. The sampling index map contained only the five target rows. The complete physical backing storage was compared around this replay, with only actual live-row writes at their permitted stream offsets masked. No outside byte changed in the instrumented padded graph. Equal-width R2/R3 comparisons also check the contents of the target writes and the layer-0 residual. This is evidence against a dummy write, an upstream projection difference or an eager fallback causing this specific first divergence.

The Prelude boundary does not execute sampling or request termination. No all-stage guarantee about stale workspaces, no proof for H100/NVLink or other EXP02 cases, and no threshold-based promotion of the historic strict FAIL follow from it. Selected inter-operator boundaries were observed; softmax internals and individual expert GEMMs were not materialized. The independent reduction replay avoids depending on those unobserved internals for first-cause attribution.

For #257, retain the original strict failure and report the matched-width numerical control alongside it. The results do not warrant changing padding addresses or Short Conv. A product requirement for bitwise invariance across physical widths would require a separate decision about reproducible collective arithmetic or fixed collective geometry, with performance and model-level testing before enabling it. The dataset does not qualify other hardware or general end-to-end correctness.

## Upstream counterfactual and control admission

The pre-#257 Plugin2 baseline `704326a12f8a5ca5fc2cd3bdcbd04456931534d5` ran both exact widths on the same four GPUs, weight checkpoint and KV budget. Upstream Exact 5 (`022a10b3`) and upstream Exact 8 (`b87bb0de`) each matched the corresponding candidate's five real rows on all 24 layer-0 taps and all 12 persisted Prelude KV/conv views, across all four ranks. The same first divergence thus occurs with the plugin feature absent. See `upstream-baseline.json`.

In accepted R2, all five targets used input token 42 at position 64 and all controls token 42 at position 3. The position-61 control admission and R0 import are causal interventions. The unmodified exact-eight scheduler trajectory alone did not produce eight full-depth rows with these five targets at 64 under the 168-block pool. The observer saw no preemption in the accepted path; the original histories of the five targets were explicitly restored, since some prior results of their different batching history had already diverged. After remapping, the true histories matched exactly. Across the 96 logical owners, the mapped read/write domains including current writes were 960 backend page slices for the targets and 288 for the controls per rank. Their intersection was empty. These counts include the view's physical byte offset within a common backing allocation; they are not scheduler block counts.

The pinned RLT `vllm_rlt/worker/input_batch.py:275–304` constructs separate live-request indices and padded device arrays. In pinned vLLM `vllm/models/inkling2/nvidia/ops/sconv.py:227` the conv uses `slot >= 0`, and the KR/V write at line 842 masks a negative KV slot. These source checks complement the observed -1 slots and backing-store witness. Rank-local cache ownership was evaluated using actual offsets and strides. The independent collective intervention changes only trailing rows and never calls these state-writing paths.

| Target at position 64 | Differing elements after TP sum, out of 2,304 | Max absolute difference |
| --- | ---: | ---: |
| qualC8s0 | 0 | 0 |
| qualC8s1 | 133 | 0.001953125 |
| qualC8s2 | 288 | 0.00390625 |
| qualC8s3 | 405 | 0.00390625 |
| qualC8s4 | 541 | 0.00390625 |

The counts above apply to each rank after the collective; summing across rank replicas would count each returned difference four times. Only the five target rows enter these figures.

## Independent repetitions

| Arm | Uninstrumented (operator taps off) | Operator witness | All persisted outputs match first run |
| --- | --- | --- | --- |
| R1 | 58f68fa4, 123202a6, 2ecc2bb2 | e722bc92 | True |
| R2 | 0af29f94, 722403df, 1e6d5613 | 1b4640ac | True |
| R3 | aff7d0a2, f7a5fec6, 8b2ab544 | 89b22c8c | True |

Independent process starts were used for every arm entry. All comparisons in this table cover the five target rows, four ranks and twelve persisted views. The operator taps were collected in the separate witness executions.
