# Inkling 多卡推理优化导读 · 四个 PR 的收益与取舍

[English](MERGE-REVIEW.md) · [九组性能对照](#九组配置的性能对照) · [提交与独立 Diff](reports/STATUS.md) · [#257 审查意见](reports/257-REVIEW.md) · [W1–W7 数据表](reports/W1-W7.md) · [实验索引](README.md)

在两张 H100 上，**32 个长提示同时到达时，吞吐从原生的 193 tok/s 提到 431 tok/s，加上调度优化后达到 510 tok/s**。同一组请求的首 token P95 等待时间从 **19.45 秒**降到 **8.67 秒**，再降到 **6.76 秒**。

我建议先审 [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257)，再并行审 [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) 和 [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293)。前三项合用已达到 W1–W7 的全部 70 项中位数门槛。[#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) 保持 **Draft**。我想单独和维护者讨论，如果能让长请求更早完成，我们愿意让新来的短请求多等多久？

## W1–W7 与原生 vLLM 对照

| 双 H100 SXM，TP2 | 原生 vLLM | 前三项联合 F | 再加调度 G2 |
|---|---:|---:|---:|
| W1，128 输入 / 128 输出，串行 64 个请求，吞吐 tok/s | 172.17 | 179.54 | 179.62 |
| 同组首 token P95，ms | 35.95 | 30.79 | 31.21 |
| W4，4,096 输入 / 128 输出，并发 32，吞吐 tok/s | 192.56 | 430.87 | 510.00 |
| 同组首 token P95，秒 | 19.45 | 8.67 | 6.76 |
| W1–W7 五项指标均达标的工况 | 参照 | 14/14 | 14/14 |

**F** 合用 #257、#292、#293，保留原调度。**G2** 在 F 上加了 #294 的首次解码前瞻和已准入请求优先。[两组实测版本](tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch)（`61466c5` 和 `48cb5a0`）都显式启用了回执轮换和 JIT 预热，配置了五档 FULL 预填充容量及包含 72 的 PIECEWISE 桶。[默认行为](#现有服务升级后哪些默认行为会变)和[实测启动参数](tools/pr4/README.md#runtime)分开列出。

**读图时先看同一行的同一指标。** 左边是 F，右边是 G2，两边用同一轮原生 vLLM 实测值作参照。100% 表示持平，越高越好。吞吐用候选除以原生，时延用原生除以候选。TTFT 是看到第一个 token 的等待时间，TPOT 是每个请求在首 token 之后平均生成一个 token 的时间。C 是并发数，N 是每个窗口的请求数。

![W1–W7 共 14 个工况，前三项联合 F 和启用 #294 的 G2 分别对比原生 vLLM，每组 70 项中位数均达到 95%](reports/tp2-w1-w7-zh.svg)

**举例看 W4。** G2 的吞吐是原生的 **264.9%**，即约 **2.65 倍**。若只看 #294 带来的变化，应当比较同一行的 F 与 G2，吞吐从 430.87 增至 510.00 tok/s，增幅 **18.37%**。换成 W1 串行 64 个请求，这一步只提高 **0.05%**。判断调度收益要看队列里有没有请求在竞争。

[放大热力图](reports/tp2-w1-w7-zh.svg) · [绝对值与得分](reports/W1-W7.md) · [126 个窗口](reports/data/w-windows.csv) · [各轮低于 95% 的项目](reports/W1-W7.md#thresholds-and-individual-rounds)

## 怎么审这四个 PR

#292 和 #293 都基于 #257，彼此独立。#257 合入后，我会把两条分支变基到合入版本。#294 直接基于 `vllm-rlt-plugin2`。下面前三行来自对已提交版本的双卡配对补测，各自有独立对照组，百分比不能直接相加。[版本和对照关系](reports/STATUS.md)

| PR | 用户遇到的问题 | 单独改这一处，实测变化 |
|---|---|---|
| [#257 补齐批次](profiles/PROFILE-257.md) | 8 个并发请求先结束 3 个，剩下 5 个如果没有精确宽度的图，就可能退回 Eager。 | 变长 C8 吞吐从 376 提到 633 tok/s（**+68.4%**），每卡仍是 160 个图。串行 128/128 原本就能命中宽度 1 的图，只提高了 1.6%。 |
| [#292 减少进程间调用](profiles/PROFILE-292.md) | 就算图全命中，同一批请求每跑一轮 Core，CPU 还是要反复发两次调用、重算一遍输入元数据。 | 相对 #257，128/128 单请求吞吐从 138 提到 172 tok/s（**+24.6%**）。调度器照常做出 640 次决策，工作进程 RPC 从 1,280 次减到 640 次。 |
| [#293 减少预填充图启动](profiles/PROFILE-293.md) | 短提示计算本身很快，但 PIECEWISE 分段启动几十次图的开销在首 token 时延里占比很明显。 | 128 输入的首 token 中位数从 30.06 ms（#257）降到 29.58 ms（仅开预热），加上 FULL 容量后进一步降到 **23.43 ms**，每卡预填充图启动次数从 53 次压到 5 次。 |
| [#294 衔接解码、调整排队](PR4-PROFILING.md) | 用户看到第一个 token 后，可能要等一阵才看到第二个。长请求也会反复和新请求争用预算。 | 在无竞争的 F → G2 串行补测（128/128）里，前两个 token 间隔中位数从 8.66 降到 **5.15 ms**，此时没有其他请求需要重新排序。 |

## 九组配置的性能对照

**实验 01 使用 #292、#293 和 #294 的早期版本。** A 列给出原生实测值，B 是未改动的 Plugin2。B → C 看 #257。C → D 看 #292，C → E 看 #293。F 合用前三项。最后三列在 F 上分别启用 #294 的仅前瞻、已准入优先、共享准入。G2 和 G3 都保留前瞻，G3 还保留已准入优先。

![早期九组对照。固定 C8 吞吐从原生的 92.8% 提至 138.5%，变长 C8 的 ITL P95 仍落后于原生](reports/tp2-overview-zh.svg)

- **固定 C8 看补齐。** B 的吞吐是原生的 92.8%，C 达到 135.4%，F 达到 138.5%。这组负载的大部分提升在 #257 就已出现。
- **串行 128/128 看分工。** C 的吞吐得分为 80.9%，加 #292 后达到 105.0%。首 token P50 得分则从 C 的 81.0% 提到 E 的 104.2%。两项合用后，F 的吞吐和首 token P50 都超过原生。
- **变长 C8 还要看输出停顿。** F 的吞吐达到原生的 128.1%，但用户看到的相邻 token 间隔（ITL）P95 为 23.80 ms，长于原生的 19.60 ms，对应得分 82.3%。ITL 单独报告，不计入五项达标检查。

[这组实验](README.md#native-comparison)的每格取三轮中位数。绿色表示持平或更好，黄色表示达到 95% 但不足 100%，红色表示低于 95%。G1 在这一轮只跑了八种负载中的四种，横线代表没有同轮数据。65 和 72 token 边界探针另列。**审查提交版本时，单项看上表，联合看 [W1–W7](#w1w7-与原生-vllm-对照)。**

[放大九组图](reports/tp2-overview-zh.svg) · [各格数据](data/tp2/vs-native.csv) · [历史版本](data/tp2/revisions.json) · [G1 后续补测](README.md#lookahead-retest)

## #257 的审查重点

**5 个真实请求可以借用 8 行图。多出来的 3 行不能占用请求的 KV 页、改写短卷积状态或参与采样。** Inkling 先跑 Prelude，再跑若干轮 Core，最后跑 Coda。FULL 捕获一个完整阶段，PIECEWISE 分段捕获。每个阶段完成后，调度器照样可以调整批次。

- **谁来决定用哪张图？** 根据 `@bjf-frz` [撤回调度器标记的后续意见](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4907810851)，调度器照常安排阶段，不再传递 `full_depth_decode`。Worker 根据当前操作的 `step.spans` 分类。每个请求各解 1 个 token 时按行数选 FULL 图（同一 Core 执行组仍须处于相同轮次、且最后一轮标记一致）。预填充、分块和混跑（包括最后只剩 1 个提示 token 的分块）按总 token 数选 PIECEWISE 图，由 Graph Manager 挑能装下的最小公共尺寸。
- **某张卡少录了一张图怎么办？** 启动时 `parallel_graph.py` 通过 TP CPU 通信组交换一次各卡实际捕获的图清单，只保留模式、操作、Pass 和布局在所有卡上都兼容的尺寸。**无需每步增加集合通信。** 选图前没有公共尺寸，所有卡一起走 Eager。选图后某张卡绑定失败，工作进程会退出，让执行器停止整组。此时其他卡可能已进入集合通信，单卡回退有挂死风险。补齐命中（5→8）和精确命中（8→8）遵循同一规则。
- **还保留哪些限制？** 已去掉层数、隐藏维度、固定三循环、`variable_depth` 和 TP2/TP4 白名单。实际要求包括每个 Pass 有独立 KV、注意力和短卷积后端能屏蔽补齐行、MP 执行器能监控子进程退出。实测覆盖 TP2 和 TP4。TP8、多机和真实 NCCL 故障恢复仍待验证。
- **DP2 进展如何？** 之前审稿时维护者提到原生 DP 同步出宽度 3、插件又扩成 4 的断言错误。[我在评论里请教了复现分支](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4910249045)，同时先把保护逻辑补进了输入构造器（已配 CPU 单测，确保保留原生已同步宽度）。因为当前 `LoopWorker` 仍限制 `DP=1` 和 `PP=1`，DP2 真机还没法直接跑，后续拿到复现分支我可以第一时间补测。

[逐条核对 10 条审查意见、代码行与测试](reports/257-REVIEW.md) · [H100 状态检查](data/padding/correctness.json) · [RTX 3080 Fixed 和 VarLoop](data/rtx3080/correctness.json)

## 现有服务升级后，哪些默认行为会变？

| PR | 不改启动参数时 | 建议怎么调 |
|---|---|---|
| #257 | 插件 CLI 默认仍是 Eager。只要开了 CUDA Graph 且满足条件，TP 补齐就会自动生效，不用加新开关。 | 启动日志里看到 `RLT shared TP graphs` 就说明公共图桶生效了。 |
| #292 | 没手动指定后端、且 vLLM 自动选了本地 `mp` 时，合格的异步 Inkling TP 服务会自动合并 RPC 并在兼容的 FULL 解码图上复用 Core 输入。 | 传 `--distributed-executor-backend mp` 即可切回原生派发做对照。回执轮换默认关闭，只有确认输出卡回执堆积时再手动试开。 |
| #293 | 预热跟随原生 `enable_jit_warmup` 开关。不传 `rlt_prefill_capacities` 就不会多录任何 FULL 预填充图。 | 短提示多、首字时延优先时再按流量配容量表。显存紧张或更看重流式平稳，先用 PIECEWISE 就好。 |
| #294 | 合格的异步 FCFS Inkling 服务目前默认走 G2（`running_first`）。同步、优先级调度、其他模型和不兼容组合保持原样。 | 交互对话优先拿 G1（`lookahead`）做对照。要切回旧行为可填 `legacy`（历史脚本里的 `"default"` 仍作为 `legacy` 别名保留，注意它和省略该字段不同）。 |

<details>
<summary>怎样防止复用旧输入、选错图或提前消费采样结果？</summary>

- [#292](https://github.com/NEMOyota/vllm-rlt/blob/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d/docs/serving.md#async-tp-execution) 只在 RLT CLI 入口介入默认后端选择，绝不覆盖用户显式指定，也不影响直接用 Python 调引擎或普通 `vllm serve`。请求顺序、槽位、位置、块归属或图宽只要有变化就立刻失效重算。每 Pass 仍用独立 KV，回执轮换仅限同类无采样的解码步。
- [#293](https://github.com/NEMOyota/vllm-rlt/blob/a3aff04c0f014d27bcb3509d56668ef00cba6bfe/docs/cuda-graphs.md#optional-capacity-based-prefill) 按单 Pass 录制。在本次配置下，123 token 的新提示会走 FULL 128，而 65 token 的提示会优先走 PIECEWISE 72（避免白算到 128 行）。后续分块和混跑保持原路径，4,096 token 的八个分块里只有第一块能进 FULL。
- [#294](PR4-LOCAL.md#what-the-settings-mean) 只是趁采样回执还在路上，提前排入首次解码的 Prelude，第一个 Core 依然必须等真实 token 提交。优化路径要求各 Pass KV 独立，前缀缓存、KV 传输、推测解码、提前退出和 LoRA 都会自动跳过。

</details>

**为什么保留手动选择？** #292 自动路径下，变长 C8 的 ITL P95 从 18.96 升到 24.17 ms，开启回执轮换后回到 18.12 ms。C128 的吞吐变化在不同实验中方向不一致。#293 相对只开预热，加入 FULL 容量后每卡多占 62 MiB，变长 C8 的 ITL P95 从 17.85 升到 25.71 ms。两个预热组每卡注册 73 个编译键。正式窗口中，包括对照组在内的三组均未记录编译告警，无法据此判断冷启动收益。

<details>
<summary>查看本次联合实验用的 FULL 容量、回执轮换和调度参数</summary>

以下参数叠加在已启用 CUDA Graph 的启动命令上。`rlt_prefill_capacities` 每项为 `[总 token 容量, 最大请求槽数]`。72 是单独加到 PIECEWISE 捕获列表里的桶，框架没有写死这些尺寸。

~~~bash
--distributed-executor-backend vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor
--kernel-config '{"enable_jit_warmup":true}'
--additional-config '{"rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}'
~~~

在 #294 上，往同一份 `--additional-config` JSON 里加入 `"rlt_inkling_scheduling":"lookahead"` 即选 G1，`running_first` 选 G2，`shared_prefill` 选 G3。如果不兼容组合被显式指定优化策略，启动时会直接报错。

[各组实际启动参数](profiles/repro/launches.json) · [联合实验复现命令](tools/pr4/README.md) · [调度条件和兼容性](PR4-LOCAL.md)

</details>

## #294 默认选 G1 还是 G2？

与 F 相比，G2（`running_first`）在 14 个固定深度工况里吞吐中位数都更高，逐轮胜出 38/42 次。**各工况吞吐增幅的中位数为 1.31%，长提示高并发的 W4 为 18.37%。** 同时有 4 个工况首 token P95 变慢，8 个工况 ITL P95 变长。下图橙色标出 TTFT 或 TPOT 的 P95 变慢处。[ITL 另见明细](reports/data/three-builds.csv)。

![双 H100 上添加前瞻和已准入优先后的 14 个工况](reports/scheduling-zh.png)

**G2 让已准入的长请求更早结束，代价集中在后来排队的短请求。** 在 12 个排队场景里，G2 相对 F 全部改善了长请求完成时间 P95，但有 10 个场景的短请求首 token P95 变慢。

- **常规容量，3,072 个 KV 块。** W6、W7 的四个工况中有三个首 token P95 改善。Mixed C8、`one-long` 和 `refill-short` 中，短请求首 token P95 增加约 9–13 ms。错峰到达时变化明显，从 153 升至 414 ms，改用 G3 后回落到 270 ms。
- **同样的 11 长、5 短集中到达。** 常规容量下 G2 比 F 多等约 6.3%，但长短请求的完成时间 P95 都缩短了。容量减半后，G2 仍在 2.2 秒左右，F 则从 2.07 秒降到 0.43 秒，两者相差约 5.2 倍。下表的反序是服务启动顺序反转，请求顺序不变。

| 11 长 + 5 短 · 短请求 TTFT P95 | F 原调度 | G1 仅前瞻 | G2 前瞻与已准入优先 | G3 再加共享准入 |
|---|---:|---:|---:|---:|
| 3,072 块 · 正序 | 2,066 ms | 1,814 ms | 2,196 ms | 2,432 ms |
| 1,536 块 · 正序 | 434 ms | 431 ms | 2,251 ms | 2,266 ms |
| 1,536 块 · 反序 | 350 ms | 430 ms | 2,319 ms | 2,341 ms |

**为什么会有这个差距？** [独立的调度观测](data/pr4/opportunities.csv)记录了有多少请求被后来者抢先准入。紧张 KV 的同一组积压请求中，F 是 **9/16**，G2 是 **0/16**。全部观测场景合计，F 为 18/132，G2 为 0/132。G2 更严格地保持了到达顺序，短请求也因此可能要等前面的大请求先走。

在 G2 里，只有已准入请求能随等待次数提升优先级。16 次调度的阈值无法保证新请求在 16 次内获得执行机会。只改等待提权规则，18/18 组 CPU 回放就能复现 G2 轨迹，单改排序没有改变短请求的准入时刻。G3 允许队首最多两个完整短提示共享不超过一半的预算，条件是预计不会给长请求增加分块。这组紧张 KV 积压场景没有触发共享。

**我的建议是吞吐和长任务优先时用 G2，交互问答混在长文档里时先试 G1。** G3 在 12 个场景里有 5 个改善了 G2 的短请求首 token P95，建议保留为可选项。这些有限次到达实验无法证明最长等待时间有硬上限。如果维护者希望默认优先保护交互请求，我愿意在 #294 转为 Ready 前将默认值改为 G1。

[排队数据](QUALIFICATION.md#fairness-when-a-long-queue-forms) · [各场景中位数](data/pr4/medians.csv) · [调度回放](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue)

## 这批数据的可信度与边界

<details>
<summary>展开查看 F 与原生的 70 组绝对值和得分</summary>

![前三个 PR 与原生 vLLM 逐项对比，吞吐与时延共 70 项](reports/native-three-zh.png)

</details>

- **性能门槛。** Inkling-2 Mini VarLoop，BF16 计算，三次 Core，3,072 个 KV 块。每组 42 个正式窗口、3,144 个请求全部完成。按 [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236) 逐项核对输出吞吐和 TTFT、TPOT 的 P50/P95。三轮中位数里 F 和 G2 各有 70/70 项达到 95%。逐轮比较仍有 [5 次 TPOT P95 低于参考线](reports/W1-W7.md#thresholds-and-individual-rounds)。
- **可比性。** 每个配置只启动一次服务。W6 和 W7 用新冻结的公开 ShareGPT 语料，未复现历史样本。W3 并发 16 和 W4 的统计区间含预热，原生抢占计数共增加 18 次。W4 中 F 有 141/192 个请求的客户端间隔数与预期不符，不能把这些间隔当作 GPU 生成每个 token 的时间。
- **状态检查。** 对齐物理行和宽度后，#257 在 89 个目标请求上复现了全部 2,136 个 token ID 和对应 logprob，288 个保护页均未改写。#294 的 528 个观测请求全部释放了资源。
- **适用范围。** [四卡仅验证了 #257](README.md#four-gpu-check)。每卡捕获 55 个图，吞吐达到稠密 655 图方案的 90.7%–97.4%，每卡就绪时少用 880 MiB，吞吐仍只有原生 TP4 的 73.6%–80.9%。早期 [65 和 72 token 探针](LIMITATIONS.md)的首 token 时延也落后于原生。
- **CI 仍待通过。** [四个 PR 的文档检查已通过，CPU 检查失败](reports/STATUS.md)。远端任务在导入 `torchvision` 时停止。另一次本地 CPU 对照中，已有测试调用了 CUDA 接口。等上游修复后，我会在各分支上重跑 CI。

### 自由生成能否重复？

**在同一个服务内跨轮对比**，相同位置的提示出现不同文本或输出长度的比例为原生 **46.15%**（1,451/3,144）、F **47.84%**（1,504/3,144）、G2 **34.89%**（1,097/3,144）。三组串行的 432 对输出各自都一致。这个指标衡量复现性，无法判断回答质量。

**同一轮跨服务对比**，F 与 G2 有 1,559/3,144 对不同，其中 1,404 对来自 ShareGPT。两种配对方式不能相减。双方各自稳定复现的 433 个位置里，有 **20 个位置**两边一直不同，原因仍待定位。[输出对照图与统计方法](QUALIFICATION.md#output-behavior-and-evidence-limits) · [保留的 20 个位置](data/pr4/repeat-differences.csv)

[查看原始窗口和每轮得分](reports/W1-W7.md) · [双卡 CPU/GPU 时间线](profiles/README.md) · [运行离线核算脚本](reports/verify.py) · [交互图表，下载后打开](charts/pr4/study-03.html)
