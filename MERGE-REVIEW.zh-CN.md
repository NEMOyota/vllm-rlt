# Inkling TP 合入审阅导读

[English](MERGE-REVIEW.md) · [四个 PR 的提交与独立 Diff](reports/STATUS.md) · [完整实验索引](README.md)

## 背景、分工与审阅顺序

我沿着 Inkling 多卡执行链路把改动拆成了四个 PR。一个批次里有请求先结束时，#257 让各个 Rank 选中同一张稍大的图继续回放。有了稳定的回放路径，#292 再减少每个 Pass 的 RPC 派发，复用相邻 Core 的输入。短提示的首 Token 还受分段图启动开销影响，#293 为此增加 FULL Prefill，并按实际布局预热 JIT 算子。最后，#294 利用等待采样回执的时间提前提交首次 Decode 的 Prelude，有新请求到达时优先让已准入请求继续执行。

在 TP2 的 W4 上，从原生 vLLM 到前三个 PR 联合运行，再叠加 #294，输出吞吐依次为 **193 → 431 → 510 tok/s**，TTFT P95 从 **19.45 s 降到 8.67 s，再降到 6.76 s**。

我建议**先合 #257**。#292 和 #293 只依赖 #257，可以并行审阅，分别合入。#294 直接基于 Plugin2，我特意保留 **Draft**，想和大家一起定下调度默认值，不耽误前三个 PR 合入。

## 四个 PR 的改动、默认行为与单项收益

| PR | 解决的问题 | 保留现有启动参数，升级后有哪些变化 | 实测收益与代价 |
|---|---|---|---|
| [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) | 找不到精确匹配的图就回退 Eager | 已启用图且符合条件的 TP 自动为 FULL Decode 和 PIECEWISE 路径上的 Prefill、混合批次补齐输入。Eager 不变。 | [变长 C8](profiles/PROFILE-257.md) 每个 Rank 仍只捕获 160 张图，吞吐从 376 升至 633 tok/s（**+68.4%**）。串行 4096/128 下降 1.4%。 |
| [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) | 每个 Pass 两次 RPC，Core 重复准备输入 | 异步 Inkling TP 满足条件且由 RLT CLI 自动选择本地 MP 时，合并 RPC 并复用 FULL Decode 的 Core 输入。显式指定 `mp` 保留原生派发。 | [C1 128/128](profiles/PROFILE-292.md) 相比 #257，RPC 减半，吞吐从 138 升至 172 tok/s（**+24.6%**）。变长 C8 的 ITL P95 从 18.96 增至 24.17 ms。 |
| [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) | 短提示的分段图启动开销偏高 | 预热沿用 `enable_jit_warmup`。只有用户显式提供容量列表后，Auto 才会考虑 FULL。 | [128 Token 的 TTFT P50](profiles/PROFILE-293.md) 在 #257 上为 30.06 ms，仅预热为 29.58 ms，加 FULL 后降至 **23.43 ms**，每卡多占 62 MiB。 |
| [#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) | 首次 Decode 等回执，新请求打断长 Prefill | 仅符合条件的异步 FCFS Inkling 默认走 G2。同步、优先级调度及其他模型保持原样。 | [串行 128/128](PR4-PROFILING.md) 前两个 Token 的间隔中位数从 8.66 降至 **5.15 ms**。有竞争时，短请求可能等得更久。 |

我把回执轮换留给用户按需开启，因为不同负载对这项优化的反应并不一致。轮换后，变长 C8 的 ITL P95 回落到 18.12 ms，但 Mixed C8 的 TPOT P95 从 30.31 增至 33.34 ms。FULL Prefill 也需要显式配置容量，除了额外占用显存，实测变长 C8 的 ITL P95 还从仅预热时的 17.85 增至 25.71 ms。

<details>
<summary>哪些条件会阻止输入复用、图回放或提前执行？</summary>

- #292 在复用前核对请求顺序、槽位、Token 位置、物理块归属和图宽，其中任何一项变化都会触发输入重建。各 Pass 仍然使用独立的 KV。
- #293 同时检查图能容纳的 Token 总数和请求数，一旦进入后续分块，或同批次中已混入 Decode 请求，就沿用原有派发路径。
- #294 在最后一个 Prefill 分块的采样回执返回前，只允许首次 Decode 的 Prelude 进入异步队列，Core 0 仍要等真实 Token 提交。[适用条件](PR4-LOCAL.md#what-the-settings-mean)

</details>

<details>
<summary>联合实测的启动参数与调度选项</summary>

我在[启用图的配置](tools/pr4/README.md#runtime)中单独加了 72 Token 的 PIECEWISE 桶，同时使用以下参数。

~~~bash
--distributed-executor-backend vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor
--kernel-config '{"enable_jit_warmup":true}'
--additional-config '{"rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}'
~~~

测试 #294 时，在同一 JSON 中把 `rlt_inkling_scheduling` 设为 `lookahead`（G1）、`running_first`（G2）或 `shared_prefill`（G3）。要恢复原调度，可以显式传 `legacy` 或字符串 `"default"`。[各组启动参数](profiles/repro/launches.json)

</details>

## 联合收益与原生 vLLM 对比

我在双 H100 SXM 上以 TP2、BF16、完整三循环和 3,072 个 KV 块运行 Inkling-2 Mini VarLoop，[F（`61466c5`）和 G2（`48cb5a0`）](tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch)都显式采用上面的调优配置，F 组合 #257、#292、#293，G2 再叠加 #294。

| [W1–W7](reports/W1-W7.md) · 输出 tok/s 与 TTFT P95 | 原生 vLLM | F | G2 |
|---|---:|---:|---:|
| W1 · C1 · 128/128 · 64 个请求 | 172.17 / 35.95 ms | 179.54 / 30.79 ms | 179.62 / 31.21 ms |
| W4 · C32 · 4096/128 · 64 个请求 | 192.56 / 19.45 s | 430.87 / 8.67 s | 510.00 / 6.76 s |
| 五项指标均达标的工况 | 参照 | **14/14** | **14/14** |

![W1–W7 上 F 和 G2 相对原生 vLLM 的吞吐、TTFT 与 TPOT](reports/tp2-w1-w7-zh.svg)

**[TP4 联合热力图](reports/tp4-joint-zh.png)**。开启回执轮换后，F 和 G2 各有 [19/20 项达标](reports/TP4-JOINT.md)。G2 的 W4 吞吐达到原生的 **2.50 倍**。两组都差在 W1 的 TPOT P95，分别为 5.57 和 5.67 ms，原生为 4.77 ms。

## 审阅重点：#257 的回放契约与 #294 的默认策略

**#257 · 各 Rank 能否安全地回放同一张图？** [逐条审阅意见、代码与测试](reports/257-REVIEW.md)

- **5 个请求借用 8 行图。** 只有真实行能使用请求的 KV 页，补出的三行不能写入请求的 KV、更新 Short Conv 历史或参与采样。
- **图宽由 Worker 决定。** Worker 根据 `step.spans` 判断当前操作，每行一个 Token 的纯 Decode 按行数选 FULL，混合批次和 Prefill 按有效 Token 总数选 PIECEWISE。即使尾块只有一个 Token，也要看它是否仍属于 Prefill。Direct Core 还须对齐循环轮次和 `last_core`。
- **何时可以回退。** TP CPU 组只在启动时按模式、操作、Pass 和布局对实际捕获的图取一次交集。派发前找不到共同可用的图，各 Rank 就一起走 Eager。选定后，其他 Rank 可能已进入集合通信，任何一端绑定或回放失败都要整组退出，精确命中也一样。
- **能力检查与 DP2。** 我检查各 Pass 是否有独立 KV、Attention 和 Short Conv 后端能否屏蔽无效槽位，以及 MP 能否监控各进程退出。CPU 测试已确认，原生 DP 同步出的宽度 3 会原样保留，不再补到 4。`LoopWorker` 仍要求 DP=PP=1，我还需要[复现分支](reports/257-REVIEW.md#what-remains-open)验证 DP2。

**#294 · 默认选 G1 还是 G2？** G1 只做前瞻，G2 还优先推进已准入请求。在 TP2 上，G2 的吞吐在 14 个工况中都高于 F，增幅中位数为 1.31%，但有 4 项 TTFT P95、8 项 ITL P95 上升。

![在 F 上叠加 #294 后的吞吐和时延变化](reports/scheduling-zh.png)

在常规的 **3,072 块**配置下，4 个 ShareGPT 工况有 3 个 TTFT P95 改善。Mixed C8、`one-long` 和 `refill-short` 的短请求 TTFT P95 增加约 9–13 ms。11 个长请求和 5 个短请求集中到达时，短请求的 TTFT P95 只增加 6.3%，两组的 E2E P95 都缩短了。主要代价出现在[长短请求错峰到达](QUALIFICATION.md#which-policy-helped-which-users)时，短请求 TTFT P95 从 153 增至 414 ms，G3 让等待中的请求共享 Prefill 预算，能把它拉回到 270 ms。

| [11 长加 5 短](QUALIFICATION.md#did-the-original-backlog-penalty-repeat) · 短请求 TTFT P95（ms） | F | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| 3,072 块 · 正序 | 2,066 | 1,814 | 2,196 | 2,432 |
| 1,536 块 · 正序 | 434 | 431 | 2,251 | 2,266 |
| 1,536 块 · 服务反序启动 | 350 | 430 | 2,319 | 2,341 |

容量减半到 **1,536 块**后，G2 的短请求仍然要等约 2.2 秒，变化更大的是 F。正序测出的 **5.2 倍**差距主要来自 F 让部分后到的请求提前准入。[独立调度观测](QUALIFICATION.md#why-the-queue-matters)中，F 有 9/16 个请求被后来者抢先，G2 严格按到达顺序准入，没有出现插队。[汇总全部场景](data/pr4/opportunities.csv)，F 和 G2 分别有 18/132 和 0/132 个请求被后来者抢先。这和等待提权的适用范围有关。G2 保留了等待 16 次派发的阈值，但只有已经准入的请求才有资格提权。我在 CPU 上只调整这部分规则，就复现了 [18/18 条 G2 调度轨迹](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue)。

与 F 相比，G2 在全部 12 个场景中都缩短了长请求的 E2E P95，G1 则在其中 11 个场景缩短了短请求的 TTFT P95。**如果大家更希望默认保护交互流量，我可以在 #294 转 Ready 前把默认值从 G2 改成 G1。**

## 验证结果、适用边界与 CI

- **[RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236)。** 以三轮中位数逐项对照 95% 门槛，F、G2 各通过 70/70 项。拆开每一轮看，共有 [5 次 TPOT P95 未达标](reports/W1-W7.md#thresholds-and-individual-rounds)。W6、W7 用的是我重新冻结的公开 ShareGPT 样本。
- **状态检查。** 在物理布局相同的对照里，[#257](data/padding/correctness.json) 的 89 个检查目标共 2,136 个 Token ID 和对应的 logprob 全部匹配，288 个保护页内容保持不变。[#294](data/pr4/releases.csv) 审计的 528 个请求都已释放资源。
- **自由生成。** F 和 G2 同轮有 1,559/3,144 对输出不同。[各自重复运行](QUALIFICATION.md#output-behavior-and-evidence-limits)的 3,144 对中，原生、F、G2 分别有 1,451、1,504、1,097 对不同。筛出 F 和 G2 各自跑三轮都能重复输出的 433 个位置后，两者仍有 [20 处稳定分歧](data/pr4/repeat-differences.csv)。合入前如果需要深查，我可以按清单继续追。
- **覆盖范围。** [TP4 单测 #257](README.md#four-gpu-check) 时吞吐达到原生的 73.6%–80.9%，比密集捕获每卡节省 880 MiB。联合补测用了更大的 KV 池。TP2 的 [65 和 72 Token 短提示](LIMITATIONS.md)仍有 TTFT 差距。
- **[CI](reports/STATUS.md)。** 四个 PR 的文档检查都通过了，CPU 任务因缺少 `torchvision` 中断。我在本地还发现已有 CPU 测试调用了 CUDA，等上游修复后会重跑四个 PR。
