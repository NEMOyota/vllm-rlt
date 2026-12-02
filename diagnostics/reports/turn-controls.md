# Phase2.4 summary.json 整理表

来源：`results/b3-turn-phase24/summary.json`（候选 7bf4733）
顶层：`correctness = DIAGNOSTIC`，`archive_supported = false`（short=true，long=false）

## 1. 总览

| 场景 | seed | 卡 | archive_supported | correctness | 结论 |
|---|---|---|---|---|---|
| short | 770929007 | 5 | **true** | DIAGNOSTIC | FIA/SDPA 路径切换，可归档 |
| long | 797543261 | 6 | **false** | DIAGNOSTIC | 关闭 FIA 仍分歧，未定位 |

## 2. 配对首次分歧（FIA 开/关）

### short（位置 2，历史 [381]）

| 配对 | FIA 开启 | FIA 关闭 | association | evidence |
|---|---|---|---|---|
| A/B | 第2位 98→4316 | 相同 | disappears_with_fia_disabled | matched_fia_sdpa_sample_and_path_toggle |
| A/C | 相同 | 相同 | equal_in_both | no_observed_difference |
| B/C | 第2位 4316→98 | 相同 | disappears_with_fia_disabled | matched_fia_sdpa_sample_and_path_toggle |

### long（位置 33）

| 配对 | FIA 开启 | FIA 关闭 | association | evidence |
|---|---|---|---|---|
| A/B | 第33位 198→24 | 相同 | disappears_with_fia_disabled | matched_fia_sdpa_sample_and_path_toggle |
| A/C | 第33位 198→24 | 第33位 198→24 | persists_with_fia_disabled | unresolved_for_this_pair |
| B/C | 相同 | 第33位 198→24 | new_difference_with_fia_disabled | unresolved_for_this_pair |

## 3. 各臂 logits / margin

### short（pos 2）

| 臂 | argmax | 98 分 | 4316 分 | margin |
|---|---|---|---|---|
| A1 | 98 | 10.6875 | 10.6875 | 0 |
| B0 | 98 | 10.6875 | 10.6875 | 0 |
| C0 | 98 | 10.6875 | 10.6875 | 0 |
| B1 | **4316** | 10.6875 | 10.75 | 0.0625 |
| C1 | 98 | 10.75 | 10.75 | 0 |

### long（pos 33）

| 臂 | argmax | 198 分 | 24 分 | margin |
|---|---|---|---|---|
| A1 | 198 | 13.5 | 13.3125 | 0.1875 |
| B0 | 198 | 13.5 | 13.3125 | 0.1875 |
| C0 | **24** | 13.25 | 13.375 | 0.125 |
| B1 | 24 | 12.9375 | 13.5 | 0.5625 |
| C1 | 24 | 13.25 | 13.4375 | 0.1875 |

## 4. 对齐 head 误差（同历史前提下）

### short

| 配对 | same_history | hidden max_abs | hidden bad | logits max_abs | logits bad |
|---|---|---|---|---|---|
| A1/B1 | true | 0.0625 | 108 | 0.125 | 5524 |
| A1/C1 | true | 0.0625 | 166 | 0.1328125 | 8352 |
| B1/C1 | true | 0.0546875 | 95 | 0.125 | 5393 |
| A1/B0 | true | 0.0703125 | 84 | 0.125 | 5530 |
| A1/C0 | true | 0.0703125 | 84 | 0.125 | 5530 |
| **B0/C0** | true | **0.0** | **0** | **0.0** | **0** |
| B0/B1 | true | 0.0546875 | 83 | 0.125 | 4555 |
| C0/C1 | true | 0.0625 | 130 | 0.125 | 6772 |

### long

| 配对 | same_history | hidden max_abs | hidden bad | logits max_abs | logits bad |
|---|---|---|---|---|---|
| A1/B1 | true | 0.625 | 940 | 0.5625 | 33382 |
| A1/C1 | true | 0.3125 | 415 | 0.2734375 | 20030 |
| B1/C1 | true | 0.3125 | 529 | 0.375 | 27173 |
| **A1/B0** | true | **0.0** | **0** | **0.0** | **0** |
| A1/C0 | true | 0.25 | 457 | 0.25 | 19396 |
| B0/C0 | true | 0.25 | 457 | 0.25 | 19396 |
| B0/B1 | true | 0.625 | 940 | 0.5625 | 33382 |
| C0/C1 | true | 0.125 | 128 | 0.25 | 11477 |

## 5. 两轮路由（hits / prefill 行数 / chunks / FIA / SDPA）

### short

| 臂 | 轮 | hits | rows | chunks | fia | prefill_sdpa | decode_sdpa |
|---|---|---|---|---|---|---|---|
| A1 | 1 | [0] | 128 | 1 | 0 | 96 | 6048 |
| A1 | 2 | [0] | 200 | 1 | 0 | 96 | 12192 |
| B0 | 1 | [0] | 128 | 1 | 0 | 96 | 6048 |
| B0 | 2 | [128] | 72 | 1 | 0 | 96 | 12192 |
| C0 | 1 | [0] | 128 | 1 | 0 | 96 | 6048 |
| C0 | 2 | [176] | 24 | 1 | 0 | 96 | 12192 |
| B1 | 1 | [0] | 128 | 1 | 0 | 96 | 6048 |
| B1 | 2 | [128] | 72 | 1 | 96 | 0 | 12192 |
| C1 | 1 | [0] | 128 | 1 | 0 | 96 | 6048 |
| C1 | 2 | [176] | 24 | 1 | 96 | 0 | 12192 |

### long

| 臂 | 轮 | hits | rows | chunks | fia | prefill_sdpa | decode_sdpa |
|---|---|---|---|---|---|---|---|
| A1 | 1 | [0] | 1024 | 4 | 0 | 384 | 49056 |
| A1 | 2 | [0] | 1664 | 7 | 0 | 672 | 12192 |
| B0 | 1 | [0] | 1024 | 4 | 0 | 384 | 49056 |
| B0 | 2 | [1024] | 640 | 3 | 0 | 288 | 12192 |
| C0 | 1 | [0] | 1024 | 4 | 0 | 384 | 49056 |
| C0 | 2 | [1520] | 144 | 1 | 0 | 96 | 12192 |
| B1 | 1 | [0] | 1024 | 4 | 0 | 384 | 49056 |
| B1 | 2 | [1024] | 640 | 3 | 288 | 0 | 12192 |
| C1 | 1 | [0] | 1024 | 4 | 0 | 384 | 49056 |
| C1 | 2 | [1520] | 144 | 1 | 96 | 0 | 12192 |

## 6. 生成页生命周期与扫描

| 场景 | life C0/C1 | B0 decode = C0 借页首层 | matched_real_off_on_sample | sampled_fia_within_tolerance | local_same_input_replay | detail_needed | trace_position |
|---|---|---|---|---|---|---|---|
| short | true / true | true | B:true C:true | B1:true C1:true | false | false | 128 |
| long | true / true | true | B:true C:true | B1:true C1:true | true | true | 1024 |

### B0 生成 KV 扫描（depth 0 / layer 0）

| 场景 | 区间 | 首差异位置 | 不等行数 | K max_abs | K bad | V max_abs | V bad |
|---|---|---|---|---|---|---|---|
| short | [128,176] | null | 0 | 0.0 | 0 | 0.0 | 0 |
| long | [1024,1520] | 1024 | 337 | 0.001953125 | 0 | 0.00048828125 | 0 |

## 7. 长对话定点追踪（detail，绝对位置 1024，depth0 layer0）

| 阶段 | equal |
|---|---|
| embedding | true |
| layer_input | true |
| cos | true |
| sin | true |
| rmsnorm | true |
| q_proj | true |
| **k_proj** | **false** |

- 首观测差异：k_proj；elements=2048，bad=0，max_abs=0.001953125，index [1010]。
- 重放：`kind=linear`，`same_math_inputs`（x/weight/bias）全 true，`repeatable_isolated_difference=true`，replay_delta 与 captured_delta 逐字段相同（max_abs 0.001953125）。
- 两臂 full_capture_match / repeat_match 均 true，vs FP64 bad=0。

Source report SHA-256: eab8795daadc7383d53cf9356b1e1374714c14158756d07106796296ae6182d4
