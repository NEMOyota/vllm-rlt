# B3 FIA/SDPA Prefix-HIT 归因报告（049c79f，Phase 2.3.2）

两卡并行（卡2 edge_p17、卡0 total512_p128），每卡各跑一次 D0（HIT+SDPA）与 D1（HIT+FIA），沿用原 donor/输入/完整 16-token 输出。原始 `.pt` 留在服务器。


## 汇总结论

**`archive_supported = true`**。两例均：
- 复现历史完整输出（首次翻转位置与 token 与历史一致）；
- 命中 token 数符合预期（edge_p17=16、total512_p128=128）；
- `donor_equals_borrowed=true`、`preserved_through_release=true`（donor 释放前、target 借页后、释放前的共享页号与 K/V 摘要一致，覆盖四循环、24 层）；
- `same_donor_kv=true`、`same_sampled_qkv=true`；
- 96 次 FIA 调用页表映射与参数核对通过，`issues=[]`；
- 独立重放 `reproduced={fia:true, sdpa:true}`；
- 样本误差在原容差内：`sample_bad_elements` 三项（fia_fp64 / sdpa_fp64 / fia_sdpa）**全为 0**。

`correctness` 保持 `DIAGNOSTIC`，`finding=fia_sdpa_consistency_limit_on_tested_hit`。归因范围限于所测单次调用。

## edge_p17 / 355234819（卡2，命中 16 token）

| 臂 | hits | rows | fia | argmax | top2 | scores | margin |
|---|---|---|---|---|---|---|---|
| D0 (SDPA) | [16] | 9 | 0 | 447 | 447,302 | 12.75 / 12.6875 | 0.0625 |
| D1 (FIA) | [16] | 9 | 96 | **302** | 447,302 | 12.5625 / 12.5625 | **0.0** |

- 首次翻转：req0 position 4，447 → 302；共同生成历史 [30,447,30]。
- D1 中两 token 分数**完全相等（12.5625 = 12.5625，margin=0）**，属平局翻转。
- 重放：fia_sdpa **逐位相等**（max_abs=0.0）；两者 vs FP64 均 bad=0（max_abs 0.00405）。

## total512_p128 / 114281796（卡0，命中 128 token）

| 臂 | hits | rows | fia | argmax | top2 | scores | margin |
|---|---|---|---|---|---|---|---|
| D0 (SDPA) | [128] | 384 | 0 | 302 | 447,302 | 13.4375 / 13.4375 | **0.0** |
| D1 (FIA) | [128] | 384 | 96 | **447** | 447,302 | 13.4375 / 13.375 | 0.0625 |

- 首次翻转：req0 position 9，302 → 447；共同生成历史 [30,198,198,24,337,30,447,30]。
- D0 中两 token 分数**完全相等（13.4375 = 13.4375，margin=0）**，属平局翻转；D1 中 447 领先 0.0625。
- 重放：fia_sdpa 不等但 **bad=0**，max_abs=0.00048828125（1 个 BF16 步长），cosine≈0.99999999994；两者 vs FP64 均 bad=0（max_abs 0.00468）。

## 判断

1. **两例都是"平局附近"的翻转**：至少一侧的 top-2 margin 为 0（edge_p17 在 FIA 侧、total512_p128 在 SDPA 侧），另一侧仅领先 1 个 BF16 步长（0.0625）。这解释了为何 FIA/SDPA 路径切换会翻转 greedy 选择。
2. **两条路径都在原容差内**：fia/sdpa 相对 FP64 均 bad=0；两路径之间 bad=0。差异是 BF16 舍入级（total512_p128 的 fia_sdpa max_abs 恰为 1 个 BF16 步长）。
3. **命中数据正确**：donor KV 与借入页逐字节一致、跨释放保持、页表映射与参数核对通过，排除"命中读到错误 K/V"。
4. 因此可将这两个 B3 案例归档为 **FIA/SDPA 数值一致性限制**，模型级结果保留 `DIAGNOSTIC`。单点采样归因仅限所测的首循环首层 HIT 调用。

Source report SHA-256: 39fb5b338fe2cc41ad7484f640b060ffbeb5c149993058a7aba4241ed12bf111
