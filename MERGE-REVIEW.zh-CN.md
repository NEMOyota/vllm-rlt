# Inkling 多卡推理，四个 PR 各解决了什么？

[English](MERGE-REVIEW.md) · [提交状态与独立 Diff](reports/STATUS.md) · [#257 逐条审查](reports/257-REVIEW.md) · [W1–W7 数据表](reports/W1-W7.md) · [实验索引](README.md)

**同样两张 H100，同时处理 32 个长提示，原生 vLLM 每秒输出 193 个 token，合用前三个 PR 后达到 431 个，再加 #294 达到 510 个。** 对等待回答的用户，变化更直接。这组请求中，首个 token 的 P95 等待时间从 **19.45 秒**缩短到 **8.67 秒**，再降到 **6.76 秒**。

这是长提示集中到达时的收益。若一次只来一个短请求，减少 CPU 和 GPU 之间的提交开销更有用。若长请求已经排满队列，新来的短请求可能等得更久。建议把 #294 的默认排队策略单独讨论，前三个 PR 可以先审。

| 双 H100 SXM，TP2 | 原生 vLLM | 前三项联合 F | 再加调度 G2 |
|---|---:|---:|---:|
| W1，128 输入 / 128 输出，串行 64 个请求，吞吐 tok/s | 172.17 | 179.54 | 179.62 |
| 同组首 token P95，ms | 35.95 | 30.79 | 31.21 |
| W4，4,096 输入 / 128 输出，并发 32，吞吐 tok/s | 192.56 | 430.87 | 510.00 |
| 同组首 token P95，秒 | 19.45 | 8.67 | 6.76 |
| W1–W7 五项指标均达标的工况 | 参照 | 14/14 | 14/14 |

**F** 合用 #257、#292、#293，使用原调度，显式开启回执轮换、JIT 预热，并配置了五档 FULL 容量和含 72 的 PIECEWISE 桶。**G2** 在 F 上加入 #294 的首次解码前瞻和已准入请求优先。两列都是指定配置的结果。只合入代码不改启动参数，实际启用的功能见下文。

## 怎么审这四个 PR

建议先审 [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257)。[#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) 和 [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) 分别基于它，可分开审。[#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) 直接基于 Plugin2，仍是 Draft。以下前三行来自另一次双卡配对补测。每行都用自己的对照组，百分比不能相加。

| PR | 用户遇到的问题 | 单独改这一处，测到了什么 |
|---|---|---|
| [#257 补齐批次](profiles/PROFILE-257.md) | 八个请求先结束三个，剩下五个就可能用不上已经录好的图。 | 变长 C8 的吞吐从 376 提到 633 tok/s，**+68.4%**。每卡仍是 160 个图。串行 128/128 原本就能命中，只提高 1.6%。 |
| [#292 少发进程间调用](profiles/PROFILE-292.md) | 同一批请求每过一轮 Core，CPU 又要发命令、准备输入。 | 相对 #257，128/128 单请求吞吐从 138 提到 172 tok/s，**+24.6%**。640 个阶段仍由调度器逐次派发，工作进程调用从 1,280 次减到 640 次。 |
| [#293 减少提示处理时的图启动](profiles/PROFILE-293.md) | 短提示的实际计算很快，分段启动的开销却很显眼。 | 128 输入时，首 token 中位数从 30.06 ms 到只加预热的 29.58 ms，再到加 FULL 的 **23.43 ms**。每卡处理提示时的图启动从 53 次减到 5 次。 |
| [#294 衔接解码、调整排队](PR4-PROFILING.md) | 第一个 token 已生成，第二个却迟迟不来。长请求也会反复排队。 | F → G2 的串行补测中，前两个 token 的间隔中位数从 8.66 降到 **5.15 ms**。空队列里没有竞争者，这条证据只支持前瞻收益。 |

## #257 的审查重点

**五个真实请求可以借用八行图。多出来的三行不能占用请求的 KV 页、改写短卷积状态或参与采样。** Inkling 先跑 Prelude，再跑若干轮 Core，最后跑 Coda。FULL 录下一个完整阶段，PIECEWISE 分段录制，调度器仍能在阶段之间调整批次。

- **谁决定能不能用图？** bjf-frz [后续明确撤回](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4907810851)了让 Scheduler 传 `full_depth_decode` 的建议。现在调度器照常选下一步，Worker 只看当前操作。每个请求各解一个 token 时按行数选 FULL 图。同一 Core 执行组仍须处于相同轮次，且最后一轮标记一致。预填充、分块或混跑按总 token 数选 PIECEWISE 图，最后只剩一个提示 token 也算预填充。Graph Manager 选能装下的最小公共尺寸。
- **某张卡少录了一张图怎么办？** 并行执行层在启动时交换一次实际捕获结果，只保留各卡模式、操作、Pass 和布局都兼容的尺寸。每步不用额外同步。选图前没有公共尺寸，各卡一起走普通执行。选定后某张卡绑定失败，进程退出，由执行器处理整组失败。其他卡可能已经进入集合通信，单卡擅自回退会有挂死风险。5→8 和 8→8 同样处理。
- **是否只支持某个模型和两张卡？** 代码按每个 Pass 独立的 KV、支持屏蔽补齐行的后端和可监控子进程退出的执行器判断。层数、隐藏维度、三循环和 TP2/TP4 都不再是白名单。实测涵盖 TP2、TP4。TP8、多机和真实 NCCL 故障恢复尚无验收结论。
- **DP2 呢？** 维护者报告过原生已同步宽度 3、插件又改成 4 的错误。[作者 NEMOyota 追问了复现分支](https://github.com/InferMatrixLab/vllm-rlt/pull/257#discussion_r4910249045)。新逻辑保留已同步的宽度，CPU 有对应检查。当前 Worker 仍要求 DP=1、PP=1，DP2 真机验证待补。

[逐条核对 10 条意见、代码行和测试](reports/257-REVIEW.md) · [H100 状态检查](data/padding/correctness.json) · [RTX 3080 Fixed 和 VarLoop](data/rtx3080/correctness.json)

## 现有服务升级后，哪些行为会变？

| 选项 | 不改启动参数时 | 建议如何选 |
|---|---|---|
| #257 | 插件 CLI 默认仍用 Eager。已开 CUDA Graph 且符合条件时自动补齐，与 TP1 共用配置。 | 看启动日志 `RLT shared TP graphs`。不需要新开关。 |
| #292 | 未指定执行器、原生会选本地多进程的合格异步 Inkling TP 服务自动合并调用。兼容的 FULL 解码图还能复用 Core 输入。 | 显式 `--distributed-executor-backend mp` 保留原生派发。回执轮换需手动开，适合输出卡持续落后的负载。 |
| #293 | 预热跟随原生 JIT 配置。没指定容量就不额外录 FULL 预填充图。 | 短提示多且首 token 优先时再指定容量，之后自动选图。显存紧或更重视平稳输出时先保留 PIECEWISE。 |
| #294 | 合格的异步、先到先服务 Inkling 默认 G2。同步、优先级调度、其他模型及不兼容组合保持原路径。 | 交互服务优先对照 G1。要恢复原行为用 `legacy`。显式传 `"default"` 也是旧行为，和省略配置不同。 |

<details>
<summary>怎样避免复用旧输入、选错图或提前消费采样结果？</summary>

- [#292](https://github.com/NEMOyota/vllm-rlt/blob/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d/docs/serving.md#async-tp-execution) 仅在 RLT 命令行入口自动选择执行器，尊重用户显式设置。直接用 Python 创建引擎或启动普通 vLLM 不受影响。请求顺序、槽位、位置、块归属或图宽变化就重新准备输入。每个 Pass 仍有自己的 KV，回执轮换仅适用于同类、无采样的解码步骤。
- [#293](https://github.com/NEMOyota/vllm-rlt/blob/a3aff04c0f014d27bcb3509d56668ef00cba6bfe/docs/cuda-graphs.md#optional-capacity-based-prefill) 每次只录一个 Pass。按本次配置，123 个 token 的新提示可用 FULL 128，65 个 token 的提示用 PIECEWISE 72，省去补到 128 行的计算。后续分块和混跑仍走原路径。4,096 输入的八个分块中只有第一块可用 FULL。
- [#294](PR4-LOCAL.md#what-the-settings-mean) 可以在等采样回执时提前排入首次解码的 Prelude。第一个 Core 仍必须等真实 token 提交。优化要求各 Pass 的 KV 独立，前缀缓存、KV 传输、推测解码、提前退出和 LoRA 都不走这条路径。

</details>

**为什么保留选择权？** #292 自动路径让变长 C8 的逐 token 间隔 P95 从 18.96 升到 24.17 ms，轮换后为 18.12 ms。#293 加 FULL 相对只预热，每卡多用 62 MiB，间隔 P95 从 17.85 升到 25.71 ms。预热组每卡注册 73 个编译键，正式窗口里三组都没有编译告警，无法据此声称冷启动更快。

<details>
<summary>查看本次 FULL 容量、回执轮换和调度配置</summary>

下面是已有 Graph 启动命令上的可选参数。`rlt_prefill_capacities` 每项为 token 容量和请求槽数。72 是这批请求另配的 PIECEWISE 桶。框架没有写死这些数字。

~~~bash
--distributed-executor-backend vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor
--kernel-config '{"enable_jit_warmup":true}'
--additional-config '{"rlt_prefill_capacities":[[64,1],[128,2],[192,2],[256,2],[512,4]]}'
~~~

在 #294 上，把 `"rlt_inkling_scheduling":"lookahead"` 合入同一份 `--additional-config` JSON 即可选 G1。G2 用 `running_first`，G3 用 `shared_prefill`。只开某一项时保留相应参数即可，明确选了不支持的优化组合会报配置错误。

[各组实际启动参数](profiles/repro/launches.json) · [联合实验复现命令](tools/pr4/README.md) · [调度条件和兼容性](PR4-LOCAL.md)

</details>

## #294 最值得讨论的取舍

G2 在 14 个工况里吞吐中位数都提高了，逐轮胜出 38/42 次。**各工况提升幅度的中位数为 1.31%，长提示高并发的 W4 提升 18.37%。** 同时有 4 个工况首 token P95 变慢，8 个工况输出间隔 P95 变长。下图橙色标出两项 P95 中变慢的部分。

![双 H100 上添加前瞻和已准入优先后的 14 个工况](reports/scheduling-zh.png)

**在排队实验里，长请求更早结束，短请求更晚开始。** 相对 F，G2 在 12 个队列场景里都改善了长请求完成时间 P95，短请求首 token P95 却有 10 个变慢。下面是同一组 11 长、5 短请求，KV 预算减半到 1,536 块时的结果。

| 短请求首 token P95 | F 原调度 | G1 仅前瞻 | G2 前瞻＋已准入优先 | G3 再加共享准入 |
|---|---:|---:|---:|---:|
| 正序 | 434 ms | 431 ms | 2,251 ms | 2,266 ms |
| 反序 | 350 ms | 430 ms | 2,319 ms | 2,341 ms |

**为什么会等这么久？** G2 只有在请求准入后才会按等待次数提升优先级。16 次调度的提权阈值不能保证新来的请求在 16 次以内获得执行机会。CPU 回放中，只改变这条提权规则就能在 18/18 组复现 G2 的调度轨迹，单改排序则没有改变短请求的准入时间。G3 允许队首最多两个完整提示共享不超过一半的预算，前提是预计不增加分块。最拥挤的这组没有触发共享。有限次持续到达测试无法保证最长等待时间。

建议吞吐优先的服务用 G2。短问答混在长文档里的服务先试 G1。G3 在正常容量的错峰场景把短请求首 token P95 从 414 降至 270 ms，但在 12 个场景中只比 G2 改善了 5 个，适合按流量选用。[队列数据](QUALIFICATION.md#fairness-when-a-long-queue-forms) · [调度回放](PR4-LOCAL.md#which-part-of-running-first-changes-the-queue)

## 如何判断这些结果能否推广

![前三个 PR 与原生 vLLM 逐项对比，吞吐与时延共 70 项](reports/native-three-zh.png)

- **测试口径。** Inkling-2 Mini VarLoop，BF16 计算，三次 Core，3,072 个 KV 块。每组 42 个正式窗口，3,144 个请求全部完成。吞吐用候选除以原生，时延用原生除以候选。按 [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236) 比较吞吐、首 token 时延及后续平均每 token 时延的 P50/P95，逐项取三轮中位数。两组各 70/70 达到 95%。逐轮看，仍有 [5 次 TPOT P95 低于门槛](reports/W1-W7.md#thresholds-and-individual-rounds)。
- **可比性。** 每个配置只启动一次服务。W6、W7 使用重新冻结的公开 ShareGPT 样本。原生在 W3 并发 16 和 W4 的计数区间合计多出 18 次抢占，计数包含预热。W4 中 F 有 141/192 个请求的流式事件间隔数不匹配，不能据此推断每个 token 在 GPU 上的耗时。
- **正确性。** #257 在物理行和宽度对齐时，89 个目标请求的 2,136 个 token 和对应 logprob 全部匹配，288 个保护页未被改写。#294 的 528 个观测请求都归还了资源。自由生成另算，F 和 G2 有 1,559/3,144 对输出不同，原生跨轮有 1,451/3,144 对不同。两种配对不能相减。双方各自能重复、彼此不同的 20 个位置仍待归因。[逐项分析](QUALIFICATION.md#output-behavior-and-evidence-limits)
- **适用边界。** [单独验证 #257 的四卡实验](README.md#four-gpu-check)用 55 个图达到稠密 655 图方案吞吐的 90.7%–97.4%，每卡就绪时少用 880 MiB，但只达到原生 TP4 吞吐的 73.6%–80.9%。早期 65、72 token 短提示的首 token 时延也有缺口，见[边界样本](LIMITATIONS.md)。
- **提交状态。** [四个 PR 的文档检查均已通过，CPU 检查仍失败](reports/STATUS.md)。远端任务停在缺少 `torchvision`。建议等上游修复后重跑，保留 #257、#292、#293 和 #294 各自的改动范围。

[查看原始窗口和每轮得分](reports/W1-W7.md) · [双卡 CPU/GPU 时间线](profiles/README.md) · [运行离线核算脚本](reports/verify.py) · [交互图表，下载后打开](charts/pr4/study-03.html)
