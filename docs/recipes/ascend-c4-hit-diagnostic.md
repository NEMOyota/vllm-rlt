# B3 上复现 c4_h1 的首 token 分歧

在原 B3 容器执行。先前六项对照的目录须保留 manifest.json、references.json、c4_h1-C0.json、c4_h1-D0.json。运行时工作树固定在 7bf4733，入口自动校验权重指纹、物理卡 3、进程内卡 0、CPU 亲和性和软件栈。

```bash
cd /workspace/rlt-b3-hit-controls
git fetch https://github.com/NEMOyota/vllm-rlt.git test/ascend-prefix-final-acceptance
git worktree add --detach /workspace/rlt-b3-c4-trace FETCH_HEAD
cd /workspace/rlt-b3-c4-trace
python -m benchmarks.ascend_phase2.c4_batch \
  --controls /workspace/rlt-b3-hit-controls/results/b3-hit-controls \
  --candidate /workspace/rlt-phase2-runtime \
  --out results/c4-b3-first
```

输出目录必须是新目录。模型迁移后可加 `--checkpoint /实际权重目录`。首次只查第 0 个循环的第 0 层。原生成照常完成，每臂有一个 primer 和四个目标请求，各目标生成 16 个 token。首次 CODA 后停止记录激活。初筛使用两个独立进程，若首个差异在 Linear 或 SDPA，再用两个独立进程冻结该次调用，随后自动独立重放。所有进程依次使用同一张卡。

| 数据文件 | 读法 |
| --- | --- |
| summary.json | 核对历史全输出、首个已观测差异、首步 logits 和 LM head 输入误差，查看证据完整性 |
| screen-0-C0.json、screen-0-D0.json | 查看四请求的位置、命中量、96 个层调用的目标 Q/K/V 读入和输出回填核查、四深度的页表与私有页检查 |
| screen-0-{C0,D0}/head.pt、rows.pt | 两臂完整的目标首步 logits、LM head 输入、所选层中 target-3 各阶段的 144 行 |
| freeze-{C0,D0}/call.pt、replay.json | 选中调用的整批实参和输出、布局、相同输入检查、独立重放与 FP64 误差。仅在捕获 Linear 或 SDPA 时生成 |
| manifest.json、*.log | 运行版本、权重、历史对照来源和各进程日志 |

首次回传 summary.json、两个 screen JSON 和已生成的 replay.json 即可。异常中止时保留相应进程日志。首次窗口各阶段都相等时，summary 的 finding 为 equal_through_requested_window。在需要继续时，换新输出目录并追加 `--through-visit 4`，按连续的执行顺序覆盖至第 0 个循环第 4 层，遇到首个差异即停止扩窗。visit 编号为 depth × 24 + layer。初筛只传回所选窗口的目标行，每层的读写核查在设备上比较，最后统一取回比较标志。

可将两个 call.pt、benchmarks/c4_op_replay.py、benchmarks/w4_fia_replay.py 放到独立目录，使用相同的软件栈重放。两个 Python 文件放在同一目录。

```bash
ASCEND_RT_VISIBLE_DEVICES=3 python benchmarks/c4_op_replay.py \
  results/c4-b3-first/freeze-C0/call.pt results/c4-b3-first/freeze-D0/call.pt \
  --out results/c4-b3-first/replay-again.json
```

C0/D0 的结构签名分别为 576/448 行、96/384 次 prefill SDPA、target-3 首 token 532/30。历史全输出或接口校验失败会阻断归因并记录 INCOMPLETE。若读写、mask 或物理页有问题，应先查对应 visit。重放只有在数学输入逐位一致且两个真实调用都重复复现时才记录 repeatable_isolated_difference。Linear 重放还独立改变总行数、目标位置和伙伴值。FP64 对照同时给出原始参考与按输出 dtype 舍入的参考。阈值沿用 attention 探针的 atol=0.016 和 rtol=0.02，在 Linear 上仅用于描述误差。阶段首差和最终 token 翻转可建立关联；单个算子对最终 token 的因果贡献仍需进一步干预才能量化。模型级输出继续保留 DIAGNOSTIC。
