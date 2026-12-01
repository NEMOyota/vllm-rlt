# Phase2.3 · 910B3 的六个 Prefix HIT 对照任务

每个用例按 C0（缓存开、MISS、Paged FIA 关）再 D0（缓存开、HIT、Paged FIA 关）的顺序运行。三个物理卡并行，每臂一个独立 Python 进程和 Engine。C1、D1 直接读取原数值矩阵里相同 seed 的 C、D 文件。

| 原卡 | 用例 | seed | KV 池物理块 | C0 / D0 预期 Prefill 行数 | 历史首个分歧（生成序号从 1 开始） |
|---|---|---:|---:|---:|---|
| 3 | c4_h1 | 421559278 | 200 | 576 / 448 | target-3，第 1 位，532 → 30 |
| 2 | edge_p17 | 355234819 | 24 | 25 / 9 | target-0，第 4 位，447 → 302 |
| 0 | total512_p128 | 114281796 | 264 | 512 / 384 | target-0，第 9 位，302 → 447 |

每臂按原矩阵运行一个完整 donor（输出预算 1），接着提交固定 target 批次（每请求生成 16 个 token）。C0 的 donor 来自原夹具的 miss 序列，D0 使用原 donor，三个用例均没有 filler。C0、D0 沿用 BF16、16-token 页、greedy、固定四循环、原调度预算和 CPU 亲和性。脚本只观察目标 Prefill 的调度记录与 SDPA 调用形状。

## B3 运行命令

从实验脚本 checkout 运行，使用原 Phase2 容器。将路径指向 B3 的原始 npu 结果目录和冻结运行时 worktree。输出使用新目录。

```bash
python -m benchmarks.ascend_phase2.hit_controls run \
  --source /实际路径/results/phase2-910B3/npu \
  --candidate /实际路径/rlt-phase2-runtime \
  --out "$PWD/results/b3-hit-controls"
```

运行时须为 `7bf4733`。启动前会读取原 `manifest.json` 和三个 seed 对应的六份 `seed-<seed>-{C,D}.json`，校验权重指纹、卡型、卡号、输入及历史输出签名。若权重迁移，可附加 `--checkpoint /实际模型目录`。运行期间会打印每个 worker 的启动消息，并为每个任务单独保存日志。

## 看结果

- `summary.csv` 列出三个历史分歧位置在 C0/D0/C1/D1 的 token 及判读。
- `summary.json` 列出控制条件是否齐全、四组完整输出配对的首个分歧、逐请求所有不同位置、命中数和 Attention 调用数。历史记录没有的 SDPA 和 Chunk 字段保留为空。
- `<case>-C0.json` 和 `<case>-D0.json` 保留全部请求的输出、退出深度、配置、donor 指纹、资源释放、Prefill 请求顺序、绝对位置、packed 左闭右开行区间和实际 SDPA 参数形状。`sdpa` 统计整个 target 批次到全部结束，`prefill_sdpa` 仅统计 target Prefill。
- `references.json` 保存本次使用的六个历史记录片段。可在已有输出目录使用 `python -m benchmarks.ascend_phase2.hit_controls report --out "$PWD/results/b3-hit-controls"` 离线重建汇总。

控制条件符合时，历史异常继续标记为 `DIAGNOSTIC`，命令成功退出。数据缺失或控制条件不匹配时，报告标记 `INCOMPLETE`，命令以非零状态退出。先看 `C0/C1` 的完整输出是否一致，再看 `C0/D0`。如果只有 D1 翻转，则对同输入后缀 Attention 做冻结重放；如果 D0/D1 完整输出也相同且均偏离 C0，分歧在关闭 FIA 后仍存在。后者对冷请求优先核对 packed 行位置和 Linear 的输入形状，对自身命中请求优先核对 donor 写入、D 读回和 C 冷算的逻辑 KV。
