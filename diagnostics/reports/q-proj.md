# B3 c4_h1 逐算子追踪报告（6b036e2）


## 结论

- **target-3 首 token 仍为 532 → 30**：C0 输出 `[532,290,30,447,...]`，D0 输出 `[30,447,30,447,...]`，与历史一致。
- 首个差异出现在 **0/self_attn.q_proj**（首循环首层），不是 SDPA、不是 Linear 之后的算子：embedding / cos / sin / layer_input / input_layernorm 全部逐位相等，q_proj 开始不等。
- 该差异是**固定输入下的可复现差异**：`finding = isolated_fixed_input_difference`，`replay.reproduced = true`，`repeatable_isolated_difference = true`。
- 两臂相对 FP64 均 `bad=0`（在容差内），且各自 `full_capture_match=true`、`repeat_match=true`；差异属 BF16 GEMM 的舍入级差异，经 24 层传播后放大到 lm_head 输入（hidden max_abs 0.375，logits max_abs 0.4375），使原本领先 0.0625 的 532 被 30 反超。

## 追踪阶段（screen-0，visits 0–1）

| stage | equal |
|---|---|
| 0/embedding | true |
| 0/cos | true |
| 0/sin | true |
| 0/layer_input | true |
| 0/input_layernorm | true |
| **0/self_attn.q_proj** | **false** |

- q_proj 差异：elements=294912，bad=0，max_abs=0.0078125，mean_abs=7.7e-08，cosine≈0.9999999998，max_error_index=[10,569]。
- 因首个差异落在 `_proj`（Linear），脚本自动进入 freeze 窗口并独立重放，符合设计分支。

## 独立算子重放（replay.json）

- `kind=linear`，`stage=0/self_attn.q_proj`；`same_math_inputs`：x / weight / bias **均为 true**（数学输入完全相同）。
- `replay_delta` 与 `captured_delta` **逐字段相同**（max_abs 0.0078125，index [10,569]），`repeatable_isolated_difference=true`。
- 两臂 vs FP64：bad=0，max_abs=0.0312；vs rounded FP64：bad=0，max_abs=0.0078125。
- 布局：C0 x=[576,2048]，D0 x=[448,2048]，weight 均 [2048,2048]，stride 连续、dtype bf16、offset 0。

### 形状/位置对照（controls）

| 对照 | 结果 | 说明 |
|---|---|---|
| total_rows_only | 不等，max_abs 0.0078125，index [10,569] | 仅改总行数即可复现同一 delta |
| position_only | 不等，max_abs 0.0078125，index [60,1311] | 仅改 target 起始位置也会产生差异（不同 index） |
| **companions_only** | **逐位相等（max_abs 0.0）** | 仅改同批伙伴内容**不产生差异** |

即：q_proj 的差异由**参与 GEMM 的行数/位置（形状与内存布局）**触发，与同批伙伴的数值内容无关；companion 内容不影响目标行。

## 页表与 attention 核对

- 四循环（depth 0–3）页表 checks 全为 true：`private_pages/live/in_pool/packed/positions/owners/read_table/writes/contexts`。
- C0：每循环 pages 9 块（156..164 / 166..174 / 176..184 / 186..194），bounds=[0,144,288,432,576]，每请求 start=0,end=144。
- D0：每循环 pages 9 块（124..132 / 134..142 / 144..152 / 154..162），bounds=[0,16,160,304,448]，target-0 start=128,end=144，其余 0..144。
- attention 记录 4 条（visit 0/24/48/72，对应四循环），C0 row=3、q/k/v shape=[4,16,144,128]；D0 row=0、shape=[1,16,144,128]；`operand_errors` 均为空。目标 Q/K/V 与页表均自洽，无越界/错位。

## 判断

1. c4_h1 的翻转根源在**首层 q_proj 的 BF16 GEMM**：相同数学输入、不同批次行数/位置下，硬件 GEMM 产生 1 个 BF16 步长（0.0078125）量级的可复现差异，两臂都在 FP64 容差内。
2. 该差异**与 companion 内容无关**（companions_only 逐位相等），只与行数/位置（形状与布局）有关，说明是 GEMM 分块/累加顺序对形状敏感，而非命中数据被错误读取。
3. 结合 48caa23 结论（c4_h1 在 FIA 关闭时仍翻转），本条链完整：命中改变 prefill 行数（576→448）与 target 起始位置 → q_proj GEMM 形状变化 → BF16 舍入差异 → 逐层放大 → 首 token 532→30。**不是 Paged FIA、不是页表或命中逻辑错误。**

Source report SHA-256: 3bdfd361ac3a9486e9f31d346b72473af3be2e522b04b058a59c304d8391ceda
