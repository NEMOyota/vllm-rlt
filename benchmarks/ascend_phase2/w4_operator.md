# Phase2.2 · 910B3 W4 冷请求的 Attention 分歧

本实验追踪 `target-6`。冻结候选为 `7bf4733`，B0 关闭 Paged FIA，B1 开启 Paged FIA，两臂均关闭 Prefix Cache。历史 B0 与上游的 32 × 128 个输出 ID 完全相同，B0/B1 第一个分歧是该请求的第 9 个生成 token（数组索引 8），分别为 198 和 447。运行时配置、权重校验、工作负载 seed 797543261、完整预热和 32 个请求的提交顺序沿用原审计。预期每臂处理 131072 个 prefill token，零命中，151 个 prefill 批次。

## 源码与观测边界

| 冻结源码 | 对本例的意义 |
|---|---|
| `vllm_rlt/models/ouro.py:172`，`OuroAttention.forward` | 每层先投影，给 Q/K 加 RoPE，将 K/V 写入本层及本循环深度，再进行 Attention。 |
| `vllm_rlt/worker/metadata.py:233`，`MetadataBuilder.build_packed` | 按请求顺序生成绝对位置和 Q 的累积边界，按分配对象及深度取物理页。每个请求的 KV 长度为当前分块的绝对结束位置。 |
| `vllm_rlt/core/kv_cache_manager.py:1149`，`_attend_prepared` | 核查已写入的前缀，优先尝试 packed 后端，回退则使用原来的 `attend_metadata`。 |
| `vllm_rlt/kernels/ascend_attention.py:341`，`AscendPagedPrefill` | 对原池取 view。FIA 页号为物理块号乘层数再加层号，TND 的 Q 边界累积、分页 KV 长度逐序列传入，使用压缩的右对齐因果 mask。 |
| `vllm_rlt/kernels/ascend_attention.py:193`，`AscendAttention._forward` | W4 异形或续块的原路径逐序列 Gather，以连续 BNSD 输入调用 Torch SDPA。 |
| `vllm_rlt/models/ouro.py:294`，`OuroForCausalLM.coda` | 在 CODA 批次内按真实请求行保存第 9 步的 LM head 输入、完整 logits 和前 8 个输出。 |

`capture` 分别启动两个独立进程。探针只装在预热后的目标阶段，完整保留 4096 输入、128 输出、32 客户端、5280 物理块、驻留上限 32、1024 的调度预算和 256-token Chunk。通过原 manifest 校验权重 SHA，并从旧审计复用物理卡及 CPU 亲和性。每臂须复现该臂历史完整输出、命中、分块、计数及资源释放。B0 和 B1 的新逐步调度轨迹必须完全一致。旧报告仅记录请求级 spans 和汇总计数，因此与历史的检验限于当时保存的字段。

脚本逐次读取 target 所在 FIA 调用的实参，校验长度、右对齐 mask 格式、活跃页、逐层映射和 K/V view 的形状、stride 及存储地址。逐层记录 target 当前分块或 Decode 行的 hidden、RoPE 后 Q/K、V 及 Attention 输出的字节指纹，直到第 9 步。保存一份完整异常调用所用的逻辑 Q/K/V、实际输出、页号及原池形状。在这次调用上，还逐序列对照 RLT 实际 Gather 给 SDPA 的操作数、FIA 页视图读回值以及按 allocation/depth 独立读回的 KV。若所有同输入的 target 行逐位相同，则保存第一条真实调用作为对照，报告会将 `first_same_input_shadow_difference` 置空。

## 在 B3 执行

从诊断脚本的 checkout 运行。将前三个路径设为 B3 容器中的实际目录。环境使用原 CANN、torch_npu 和模型。权重目录迁移时给整模型命令加 `--checkpoint /新目录`。

```bash
AUDIT=/实际路径/results/phase2-910B3/npu
B0=/实际路径/results/w4-b0-check
CAND=/实际路径/rlt-phase2-runtime
OUT="$PWD/results/w4-operator-b3"
COMMON=(--audit "$AUDIT" --b0 "$B0" --candidate "$CAND" --out "$OUT")

python -m benchmarks.ascend_phase2.w4_diagnose capture "${COMMON[@]}"
```

先看 `B1/summary.json` 的 `failed_checks`、`same_first_eight`、`earliest_observed` 和 `earliest_by_phase`。`first_same_input_shadow_difference` 比较同一次 B1 调用的两种 Attention 输出。`earliest_observed` 比较两个独立整模型进程在对应位置的数据。两种首次差异可能发生在不同位置。若接口审计失败，查看对应臂的 `interface_error.json` 和 `worker.log`。

## 独立算子实验

独立脚本可复制到仓库外使用。随机重放只需 shape、页表及实参 JSON。冻结重放另需 `call.pt`。两者均需 torch 和 torch_npu。压缩文件仅保存有效逻辑 Q/K/V，重放时在原始形状的物理池按记录的页号重建有效页，未使用的存储单独做扰动。只运行一次原始 B3 整模型采集即可反复重放。

```bash
REPLAY=benchmarks/w4_fia_replay.py
ASCEND_RT_VISIBLE_DEVICES=3 python "$REPLAY" --spec "$OUT/B1/call.json" \
  --out "$OUT/random.json" --issue-draft "$OUT/random-issue.md"
ASCEND_RT_VISIBLE_DEVICES=3 python "$REPLAY" --spec "$OUT/B1/call.json" \
  --frozen "$OUT/B1/call.pt" --out "$OUT/frozen.json" --issue-draft "$OUT/frozen-issue.md"
```

F1 重放原 Paged TND FIA。F2 按原 Gather 后的逐序列布局执行 Torch BF16 SDPA，并将整批输出与真实 RLT 路径逐字节核对。F3 用冻结 BF16 输入在 CPU 上做 FP64 QK、显式右对齐 Mask、softmax 和 AV，同时报告对数学参考及舍入回 BF16 的误差。沿用已有探针的 `atol=0.016`、`rtol=0.02`。F4 尝试非分页 TND FIA，对 K/V 使用累积边界，接口不支持或执行出错时保存实际报错。诊断其他精度模式可显式加 `--inner-precise N`，取值须由服务器所装 CANN 支持。

原形状输出含每个请求的 FIA/SDPA/FP64 误差；其余变体聚焦 target。脚本逐次验证 target 的 Q/K/V 指纹，分别改变批大小、顺序、伙伴长度、伙伴内容、重复 target 或物理块的排列。页重排保留层偏移。额外对无效 KV 页填入哨兵，对可见边界及未来 V 做扰动。报告记录最大及平均绝对误差、RMSE、相对 L2、余弦、NaN/Inf、最大误差坐标及超容差元素数。原始形状另做重复性核查。匹配真实 B3 调用输出后，才可把该冻结样本作为这次模型分歧的独立重放证据。

若 B3 独立复现，复制同一脚本、`call.json`，必要时再复制 `call.pt`，在 B4 的一个空闲卡上执行相同重放命令，输出到新的目录。各卡相对于 FP64 的误差和批次敏感性可独立比较；B4 与 B3 捕获输出是否逐位一致也会单独列出。本实验不会自动公开张量。出现可重复的超容差证据时，`--issue-draft` 才生成供审阅的本地草稿。

## 按需验证因果关系

```bash
python -m benchmarks.ascend_phase2.w4_diagnose one "${COMMON[@]}"
# 仅在单次替换不足以解释翻转时运行
python -m benchmarks.ascend_phase2.w4_diagnose all "${COMMON[@]}"
```

`one` 只在捕获的首次同输入差异调用上，以原 RLT SDPA 替换 target 行；`all` 对 target 经历的所有 FIA Prefill 调用进行相同替换。保留同批伙伴的原输出、自然生成历史、完整调度和输出预算。每个命令增加一个整模型 W4 进程。`target_ninth_restored` 要求前 8 个 token 与 B0 一致且第 9 个回到 198，`output_vs_B0` 另行核对全部 32 条完整输出。单次替换未恢复时，仍可能存在多层累积或同批其他请求的间接影响。

## 回传与归档

首轮优先回传 `B0/summary.json`、`B1/summary.json`、`B1/call.json`、`random.json` 和 `frozen.json`。可选干预完成后添加 `one/summary.json` 或 `all/summary.json`。本地保留各臂 `trace.json`、`fia_metadata.jsonl`、`logits.pt`、原始任务 JSON、`manifest.json` 和 `B1/call.pt`。无需传完整 profiler 数据。

保留原始 DIAGNOSTIC。若最早的观测差异已在 Attention 上游出现，可从该层的 hidden/Q/K/V 或之前分块继续调查；定位 MatMul 还需冻结该次 Linear 的输入与权重。若两种 Attention 均在参考容差内，而路径干预恢复第 9 步 token，可报告此样本的数值一致性限制及实际 logits 间隔。若独立重放超容差，应同时呈现 FIA、SDPA、非分页对照、重复性与相同输入的证据，再决定社区 issue 的归属。
