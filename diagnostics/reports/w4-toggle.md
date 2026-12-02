# B3 W4 cache-off 三臂补测：B0 定位（3617182）

- 机器：910B3，物理卡 3，CPU 亲和 [72–95]，权重与输入同原 W4 审计
- 补测脚本：`3617182`（`rlt-phase2-b0`），`benchmarks.ascend_phase2.w4_off`
- 产物：`results/w4-b0-check/{summary.json, manifest.json, W4-B0.json, W4-B0.log}`
- B0 定义：候选 `7bf4733`、Cache OFF、**Paged FIA OFF**（`ascend_paged_prefill=False`）

## 1. 判定

`summary.json.finding = **switch_reproduces_difference_on_candidate**`，`failed_checks = []`。
即：**关闭候选的 Paged FIA 后，target-6 第 9 位 198→447 的分歧消失；重新打开 FIA 又复现。** 对应任务说明中的第一种判断。

## 2. 三臂配置与计数

| 臂 | 运行时 | Paged FIA | FIA 调用 | SDPA 调用 | prefill_batches | input_sha |
|---|---|---|---|---|---|---|
| A | 4821d47 | 无（null） | 0 | 134760 | 151 | c1b7df1d… |
| **B0** | 7bf4733 | **False** | **0** | **134760** | 151 | c1b7df1d… |
| B1（原 B） | 7bf4733 | True | 13152 | 87240 | 151 | c1b7df1d… |

- 三臂输入 SHA 完全相同、prefill_batches 均为 151，调度结构一致。
- **B0 与 A 的 FIA/SDPA 计数完全一致（0 / 134760）**，确认 B0 确实关闭了 Paged FIA。

## 3. 逐请求输出对照

| 配对 | 首次分歧 | 分歧请求 | 分歧 token 数 |
|---|---|---|---|
| A / B1 | req6 pos9：198→447 | [6] | 100 |
| **A / B0** | **无** | **[]** | **0** |
| **B0 / B1** | req6 pos9：198→447 | [6] | 100 |

**结论链**：
- A 与 B0 的 32 条完整输出**逐位一致**（无任何分歧）。
- B0 与 B1 再现 target-6 第 9 位 198→447。
- 因此该翻转可**精确定位到候选的 Paged FIA 路径切换**（`ascend_paged_prefill` True vs False），而非缓存复用、发布或调度差异。

## 4. 边界说明

- 本补测只证明"分歧由 Paged FIA 开关触发"，**尚不能判定 FIA 算子本身计算错误**——需要同输入的数值参照（如 FIA vs SDPA 在同一 KV 上的逐层对比）才能定性为算子缺陷。
- 原审计的 B 轮吞吐高约 3.93% 仍不能单独作为 FIA 正式性能收益（单轮、且混杂数值分歧）。
- 三臂均 Cache OFF、零命中、零发布 Hash，已排除"复用错误 KV 页"解释。

## 5. 归档口径

- 原 phase2 全量报告 W4-AB/AD 的 DIAGNOSTIC 保留。
- 本补测作为独立证据：分歧归因于候选 Paged FIA 路径，非缓存机制；是否算子缺陷待同输入数值参照。

Source report SHA-256: 014b87280fb3060763dc22b4f1ea564aa712faf27353fd48cf95862e9798aebe
