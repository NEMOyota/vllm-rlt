# B3 Phase2.3.2 单请求 FIA HIT 收尾

入口复用 48caa23 的输入、donor、greedy、四循环、BF16、关闭 HF32 和完整 16-token 输出。运行时固定在 7bf4733。两张卡并行，每卡串行执行 D0、D1 两个独立进程。整模型合计四次，另外每例对一个真实张量样本做一次独立算子对照。

| 卡 | 用例与种子 | 池块 | HIT / Q / KV | 分歧位置与签名 |
| --- | --- | ---: | --- | --- |
| 2 | edge_p17 · 355234819 | 24 | 16 / 9 / 25 | 第 4 个，447 → 302 |
| 0 | total512_p128 · 114281796 | 264 | 128 / 384 / 512 | 第 9 个，302 → 447 |

在原 B3 容器启动。controls 指向此前六项对照目录，须保留 manifest.json、references.json 和这两例的 C0、D0 worker JSON。输出目录使用新路径。权重移动后可指定 `--checkpoint`。

```bash
cd /workspace/rlt-b3-hit-controls
git fetch https://github.com/NEMOyota/vllm-rlt.git test/ascend-prefix-final-acceptance
git worktree add --detach /workspace/rlt-b3-fia-hit FETCH_HEAD
cd /workspace/rlt-b3-fia-hit
python -m benchmarks.ascend_phase2.fia_hit run \
  --controls /workspace/rlt-b3-hit-controls/results/b3-hit-controls \
  --candidate /workspace/rlt-phase2-runtime \
  --out results/b3-fia-hit
```

脚本先检查运行时、权重和历史异常签名，再检查卡号、CPU 亲和性与软件栈。每臂对 donor 释放前、目标准入借页后、目标释放前三个时刻的共享物理页号及 K/V 原始字节摘要逐深度比较。内容覆盖全部 24 层，落盘只保留摘要。另比较两臂 donor 借出范围内的 K/V 内容。

每例采样首循环首层的真实 HIT。D0 记录实际 SDPA 的 Q/K/V、右对齐可见范围和输出摘要。D1 对 96 次 FIA 调用校验页表的物理层偏移、参数和逻辑位置，在采样处核对后缀写入及真实读取的逻辑 KV，冻结 Q/K/V 和输出。同输入的旁路 SDPA 只用于观测，模型继续消费原始 FIA 输出。独立重放复用错误二的原始形状 FIA、Gather 后的 SDPA 和右对齐 CPU FP64 参考。沿用 atol=0.016、rtol=0.02，报告非有限或超阈值元素。两臂分别保存指定 CODA 步的完整 logits，并核对共同历史、argmax 和完整生成结果。

| 文件 | 用途 |
| --- | --- |
| summary.json | 两例的实际首次翻转、共同历史、两候选的分数、分差、top-2 margin、归档条件 |
| 各例-D1/replay.json | 实参、三路误差及是否逐位复现实机样本 |
| 各例-D0.json、各例-D1.json | donor 和借用页摘要、覆盖范围、运行身份、原始输出 |
| 各例-D1/call.pt、各臂/logits.pt | 独立重放输入和完整 logits，保留在服务器 |
| manifest.json、references.json、各任务.log | 环境溯源、历史基线和异常诊断 |

可先回传 summary.json 与两个 replay.json。若 worker 中止，把对应 worker JSON 和同名日志一起回传。重新汇总只读现有结果：

```bash
python -m benchmarks.ascend_phase2.fia_hit report --out results/b3-fia-hit
```

独立复核单个样本无需模型。将 fia_hit_replay.py 与 w4_fia_replay.py 放在一起，使用原软件栈和对应卡。例如：

```bash
ASCEND_RT_VISIBLE_DEVICES=2 python benchmarks/fia_hit_replay.py \
  results/b3-fia-hit/edge_p17-D1/call.pt --out /tmp/edge_p17-replay.json
```

两个案例完整复现，KV、接口、共同历史及样本重放均通过，且对照无超阈值元素时，汇总给出 `archive_supported=true`。模型输出继续记为 DIAGNOSTIC。该结论限于两例和所采样调用；`sampled_outputs_bitwise_equal` 单列该次调用是否存在逐位差异，单点采样无法证明具体哪一层造成最终 token 翻转。证据缺失或出现异常时程序返回非零并保留已有记录。
