## 第一步：B0/B1 采集

|   |   |   |
|---|---|---|
|**臂**|**failed_checks**|**说明**|
|B0（Paged FIA OFF）|**[]**|正常|
|B1（Paged FIA ON）|**[]**|正常|

B1 关键字段：

|                                                          |                                                                                     |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| **项**                                                    | **值**                                                                               |
| same_schedule / aligned_layer_records / same_first_eight | 全 **true**                                                                          |
| **最早逐位差异**                                               | step 1041, **layer 0, depth 0, start 0**, phase prefill, fia=true（attention 输出即已不同） |
| audited_calls                                            | 1536                                                                                |
| output_vs_B0                                             | req6 pos9 **198→447**                                                               |
| target_ninth_restored                                    | false（未替换时第 9 位仍为 447）                                                              |
| lm_head_input_error                                      | max_abs 0.4375，bad 791/2048，cosine 0.99943                                          |
| logits_error                                             | max_abs 0.375，bad 25452/49152，cosine 0.99957                                        |

第 9 token 的 logits 间隔极小：

|   |   |   |   |   |
|---|---|---|---|---|
|**臂**|**argmax**|**s198**|**s447**|**margin**|
|B0|198|12.9375|12.875|**0.0625**|
|B1|447|12.75|13.0625|0.3125|

即 B0 中 198 仅领先 0.0625（BF16 的 1 个最小步长），B1 中 447 反超。**这是典型的"误差在容差内但翻转了 greedy 选择"**。

## 第二步：独立重放

|   |   |   |
|---|---|---|
|**项**|**random.json**|**frozen.json**|
|classification|**within_probe_tolerance**|**within_probe_tolerance**|
|findings|[]|[]|
|reproduces_recorded_fia / sdpa|—|**true / true**|
|fia vs sdpa max_abs|0.00098|0.00049|
|fia vs FP64 (bad)|0|0|
|重复性 fia_repeat / sdpa_repeat|逐位相等|逐位相等|
|变批内位置/伙伴长度/伙伴内容/重复请求/页排列|目标行全部不变|全部不变|
|padding_poison|逐位相等（无泄漏）|逐位相等|
|right_alignment 未来 token 扰动|逐位相等（不可见）|逐位相等|
|非分页 FIA|同样在容差内|同样在容差内|

## 结论（对应三个候选原因）

1. **排除"RLT 页表或位置有误"**：FIA 入口核对通过（same_schedule、aligned_layer_records、页表读回一致）；padding 页与未来 token 均不可见；页排列扰动不改变目标行。
2. **排除"FIA 与分页/批次形状有关的误差"**：改变批内位置、伙伴长度、伙伴内容、重复请求、物理页排列，目标行全部不变；非分页 FIA 结果一致。
3. **支持第三种解释**：FIA 与 SDPA 相对 FP64 均在容差内（bad=0，max_abs ≤0.0078），但两者之间存在 BF16 舍入级差异（max_abs 0.0005~0.001），且**首个差异出现在 layer 0 prefill 的 attention 输出**，经 24 层传播后放大到 lm_head 输入 max_abs 0.4375，最终使原本仅领先 0.0625 的 198 被 447 反超。

**即：两条路径都在容差内，误差经模型传播后改变了 greedy 选择。** 不需要第三步 `one`/`all` 替换验证（target_ninth_restored=false 是未替换时的基线，符合预期）。

Source report SHA-256: 16c1f19090a84795848a51aec8edd9229afe62c0a02347c4e4a307859efa1013
