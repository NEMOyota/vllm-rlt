# Phase2.4 · B3 多轮生成 KV 数值分歧

## 现有证据

候选 7bf4733 的 Phase2 验收里，11 个多轮任务有 2 个保留 DIAGNOSTIC。P1-07（e9a7e39）的报告记录了相同的异常签名。短对话 A/C 的第二轮完整输出相同，长对话 B/C 的第二轮完整输出相同。两例均未观察到只出现在 C 臂的翻转。这个结果本身无法证明生成页的保存与借用正确。

| 原卡 | 场景、种子 | 第二轮输入 | A/B/C 命中 | 第二轮 A/B/C 首次异常 token |
| --- | --- | ---: | --- | --- |
| B3 卡 5 | 短，770929007 | 200 | 0 / 128 / 176 | 第 2 位，98 / 4316 / 98 |
| B3 卡 6 | 长，797543261 | 1664 | 0 / 1024 / 1520 | 第 33 位，198 / 24 / 24 |

P1-07 报告给出了跨用例的 B/C 诊断范围。首步 logits 最大绝对差约 0.125～0.25，首步 top-1 均相同。不同计算路径产生的 KV 最大绝对差约 0.34～7.84。这些是不同中间状态的差值，不能用来判定独立算子精度或分歧步的 margin。历史脚本仅在第二轮第一次 LM head 调用时抓 logits；Phase2 还只在长场景或默认种子抓 KV 诊断，故两个异常位置都需要补采。

## 在原 B3 容器执行

```bash
cd /workspace/rlt-b3-hit-controls
git fetch https://github.com/NEMOyota/vllm-rlt.git test/ascend-prefix-final-acceptance
git worktree add --detach /workspace/rlt-b3-turn-diagnose FETCH_HEAD
cd /workspace/rlt-b3-turn-diagnose

SOURCE=/workspace/rlt-phase2/results/phase2-910B3/npu
P107=$(find /workspace -type d -name p107-diagnose-910B3 -print -quit 2>/dev/null)
history_args=()
if [[ -n "$P107" ]]; then history_args=(--p107 "$P107"); fi

python -m benchmarks.ascend_phase2.turn_diagnose run \
  --source "$SOURCE" "${history_args[@]}" \
  --candidate /workspace/rlt-phase2-runtime \
  --out results/b3-turn-phase24
```

需要先单独审阅历史数据时，可执行以下只读提取。它使用独立输出目录，无需 NPU：

```bash
python -m benchmarks.ascend_phase2.turn_diagnose inspect \
  --source "$SOURCE" "${history_args[@]}" --out results/b3-turn-history
```

`--p107` 指向此前 diagnose 的整棵结果树。未提供时，history.json 标明原始 P1-07 文件缺失，仍检查候选的两份原始记录。指定 P1-07 时校验模型指纹、卡型、种子及实际输入。Phase2 源目录需要 manifest.json、turn-770929007.json 和 turn-long.json。入口检查候选完整 SHA、权重、卡号、软件栈及 CPU affinity。每次 run 使用新的输出目录。

## 运行范围与归因

两卡同时工作，每卡先跑 A1、B0、C0、B1、C1 各一次，任务内保留完整预热和两个真实轮次。短场景第一轮生成 64，长场景生成 512，两者第二轮均生成 128。物理池 896 块、每块 16 token、chunk 256、四个循环、BF16、greedy。A 的配置开启 FIA，但原始两轮均无命中、FIA 调用为零，历史及带探针结果核对后将 A1 同时用于 A0。历史全输出与调度计数继续作基线。B1/C1 补采分歧位置的真实 logits 与同输入 attention。故基础总数为 10 个单臂双轮任务，任一历史/结构校验失败即停止该卡的后续任务。

- C0 和 C1 在发布生成页前、donor 释放后只剩缓存持有、第二轮借入后、第二轮释放前分别检查新增页。短对话核查绝对位置 [128,176)，3 个逻辑页、12 个物理块；长对话检查 [1024,1520)，31 个逻辑页、124 个物理块。对每个物理页分别计算 K 和 V 原始字节的 SHA256，覆盖全部 24 层。核对物理页 ID、缓存索引、无别名、空闲表、引用计数序列 1/1/2/2、所有写入前沿及最后一个未执行 forward 的 token。第二轮可以合法补写 donor 的残页，发布上限在第一轮释放时核对。
- B1、C1 各冻结第二轮第一个真实 HIT 的首层 attention，沿用错误二的 FIA、SDPA 与右对齐 FP64 重放；另与对应关 FIA 臂真实 SDPA 的 Q/K/V 和输出核对。FIA 与 SDPA 的输出必须各自逐位匹配捕获。记录原阈值 atol=0.016、rtol=0.02 下的误差。一次样本只支持该调用的精度判断。
- 各臂均保留已知分歧位置的完整 logits、LM head 输入、当时已生成的真实历史、top-10、两候选分数及 margin。两臂历史相同才计算 hidden/logits 误差。若关闭 FIA 使分歧移动，summary 同时给出实际首次分歧与已知位置的共同历史检查。
- 若关闭 FIA 后 A/B、A/C、B/C 任一仍有完整输出差异，只对该场景追加一次 B0。选择首循环首层生成历史 K/V 里最早有差异的绝对位置；若该范围相等，则观察首个生成历史位置。对齐同一真实 token 的 Decode 与第二轮重新 Prefill，比较 embedding、层输入、RMSNorm、投影、RoPE、attention 和输出投影。首差发生在 Linear 时，保持完整矩阵形状和权重，使用 c4 的独立重放。若发生在 attention，按原形状重放 SDPA，比较同一行和完整可见 K/V，并在 prefill 形状上以相同逻辑输入补做紧凑页表 FIA 与 FP64 对照。上游输入已不等时保留未定位。最多共 12 个单臂双轮任务。
- 根据每对策略分别归因。关闭 FIA 后消失的分歧，需要该配对中至少一臂同时有同输入算子差异证据。持续的 B/C 差异需要匹配 C 的实际借用内容及 B0 同 token 重放。对 A 仍独有、而 B/C 全输出一致的情况，B0 内的算子重放仅作背景，报告保留 A 侧的未定位问题。

## 结果与独立复核

优先回传 REPORT.md、summary.json 和 history.json。出现生命周期异常时追加相应 C 臂的 lifecycle.json、worker JSON 和日志。head.pt、fia.pt 及条件生成的算子张量可留在服务器。重新生成报告只读取已有结果：

```bash
python -m benchmarks.ascend_phase2.turn_diagnose report --out results/b3-turn-phase24
```

每个场景的 B1/C1 冻结样本可直接独立重放。例如短场景 B1：

```bash
ASCEND_RT_VISIBLE_DEVICES=5 python benchmarks/fia_hit_replay.py \
  results/b3-turn-phase24/short-B1/fia.pt --out /tmp/short-B1-replay.json
```

若触发了 Linear 独立重放，下例使用 prefill 的多行调用作第一个参数：

```bash
ASCEND_RT_VISIBLE_DEVICES=5 python benchmarks/c4_op_replay.py \
  results/b3-turn-phase24/short-detail-B0/prefill.pt \
  results/b3-turn-phase24/short-detail-B0/decode.pt --out /tmp/short-linear.json
```

REPORT.md 是本机实测根因分析，summary.json 的 archive_supported 为两例联合归档条件。缺失验证和未关联的配对均阻止自动归档，模型严格 token 一致性始终保留 DIAGNOSTIC。
