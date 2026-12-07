# 双 H100 第三轮实验调度与验收

本页记录审查提交 `395a475` 的历史设计和检查命令。独立验收候选已应用该补丁，当前入口与待验证能力见[统一执行器](../examples/inkling_pd/h100/QUALIFICATION-RUNNER.md)。

**最先裁决的问题是，保持相同的 513-token 历史，只改变 Short Conv 每个 head 的填充内容，D 的计算结果会不会改变。** 这一实验和有效通道负对照通过后，才启用新的 colocated/P 比较规则。P/D 继续比较全宽，另查物理搬运范围和非目标页。服务性能的主要对照是同机两张 H100 上的双 colocated、tmpfs PD、NIXL PD。单卡 colocated 给出基准。NIXL 微基准可独立诊断，不能据此签发服务性能结论。

## 证据和版本

| 项目 | 目前可支持的结论 | 第三轮补齐 |
|---|---|---|
| 原始 H100 Gate 1 / 2 | 历史 PASS。P/D 各 96 个视图、12 组、8 个 region。32-token 全状态、5 logits、自由生成通过 | 换 Pod 后短回归，复查 region、实际 READ、重映射、非目标字节和路径 |
| 原始 Gate 3 | **FAIL**。513-token 样本中 8 份组 0 Conv 各差 3,072 字。位置 510/511 的全部 8 个 head 的尾部有差异，512 一致。尾部共 24,576 字与组 8 同槽 Attention 页内容匹配。最后写入者和实际分段序列未知 | 原样复现，采真实 span、块表、动态 dispatch，扰动和自由生成 |
| CPU 回放 | 对归档中的全部 96 份历史逻辑状态，按固定配置重建语义范围。ref/P 有效字差 0、填充字差 24,576，P/D 全宽字差 0 | GPU 正式运行须由实际 owner 导出范围。原始物理页传输另设见证 |
| Gate 4 / 5、新 NIXL A–F | 本轮尚无 H100 数据。原 Phase A 的连续 READ 有 GPU Direct 实证 | 原始测试不能作为新增布局、并发深度或服务收益的结果 |

已复核候选分支 HEAD 为 `952f113e6d1c4d4090db0106ebac13e62944751b`，固定 vLLM 为 `6b013f57739fd3d7d3d009921b5391b27825cc49`，模型 revision 为 `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`。上游 `704326a`、历史 tmpfs `c3c96d7`、修复前 `31225cf`、独立 #257 `74cbb73` 仅作版本标识。固定三次 Core、per-pass KV、BF16 cache、原量化权重，保持 feature gate。如需提交，验收修订、性能工具、经数据支持的运行时优化分别管理，记录工具散列和实际运行的 Git SHA。

原包 `gate3-chunk-raa32H.tar.gz` SHA-256 为 `9328d3d8222770fae1499fc128e4003af6f3a90fe7b64865b065e1d06165c873`。原报告与张量位于原实验目录。可公开复核的摘要见[本轮验证记录](validation/RESULTS.md)。工具与本次方案位于独立目录，历史证据保留。

## 调度、依赖和预算

下列时间是排期估算。按首个实测单元的启动、运行、清理和归档时间更新剩余预算。单次 Pod 窗口优先留下可裁决的结果。

| 优先级 / 顺序 | 任务 | 放行条件或中止分支 | 估算 |
|---|---|---|---|
| 租卡前 | 本地 CPU 回放、扰动工具、源码和计时审查，接好诊断 worker 与报表 | GPU 前把见证、准入、故障注入和协议逐项走读。未接通的能力标 BLOCKED | GPU 时间 0 |
| P0.0 | 用户提供新 Pod 后复用 SSD 环境，Gate 1/2 短回归 | 任一导入、拓扑、版本、视图、32-token 对照失败，先存根因材料 | 已恢复约 10–25 分钟；新 Pod 恢复另计 |
| P0.1 | 513 原样复现 → A/B/C 和有效通道负对照 → 经批准的验收版 513 及边界组 | 动态路径缺失、扰动不具区分力、有效通道/输出/搬运/隔离有错即暂停资格认定 | 513 主用例约 45–90 分钟，其他边界按首例实测外推 |
| P0.2 | Gate 4 C1/C4/C8 和生命周期 | Gate 3 完整通过才进入。失败保存首个分歧、租约和 in-flight 轨迹 | 约 45–120 分钟，进程故障含重启 |
| P1 | Gate 5 四臂小样校准，正式交错测量；NIXL A/B 等字节配对与 C/E 拆解 | Gate 3/4 通过后才能标正式性能。独立 A/B 即使先做也标诊断 | A/B 首批 20–40 分钟。384 个闭环单元若每格 60–180 秒，共 6.4–19.2 小时，另加预热、切臂、开放环及 trace |
| P2 | 多在途、交互干扰、额外并发和压力 | 先查 D 缓冲区/句柄/源租约容量。预算用尽逐项记 SKIP，留存恢复点 | 按实际饱和深度与样本量追加 |

两张卡作为一个排他资源组，带性能计时的任务串行。相同引擎参数、无故障、无 profiler 的兼容请求复用服务，组间 drain 并核对显存、队列、KV 使用和残留句柄。扰动、故障注入、profiler 与正式计时各用干净实例。优先在 SSD 写张量、时间线和 profiler 文件，阶段结束归档、计算 SHA-256、同步到 `/workspace/results/round3-<run-id>/`，重新读盘核验。每个用例输出新目录，记录配置、状态、输入/工具摘要、退出码。原始 FAIL 与新结果分目录。

新 Pod 核对 `findmnt -T /workspace`、`findmnt -T /opt/rlt-runtime`、`df -B1` 和工具包 READY/manifest。需要恢复时使用已验证的 `/workspace/scripts/h100-volume-kit/bootstrap-local.sh --release inkling-h100-v1`，先核实该 release 实际存在。验证解释器/扩展/模型实际路径落在 SSD，并用选定候选的解释器实测 torch、CUDA、vLLM、NIXL、SM90 扩展、模型散列。记录驱动、工具链与 torch 编译 CUDA 的各自版本，实测 NV18、双向 P2P、UCX 实际选择。同一卷保留原归档。启动参数以历史归档内的 `gate3-chunk/chunk/prefill-launch.json` 和 D 侧对应文件为准。

## Gate 3 的干预和通过条件

1. **先复现。** 同一 token ID 列表和首 token，对应 ref/P 末次 Prefill CODA 后、D 第一次 PRELUDE 前；记录每个 request/rank/pass 的真实 span、逻辑位置、P 与 D 各自物理块号、分配代次、region、stride、storage offset、实际 READ 双端 descriptor。固定历史 513 的第一个完整 logits 是 ref/P 在位置 512，余四个是 ref/D 在 513–516。另开相同输入的无强制历史请求，比较 ref 与完整 PD 自由 token 序列。原脚本在 pairwise 抛错时跳过自由生成，验收适配须分别落盘、最终汇总错误；实例失效时，在干净实例完成独立对照或显式记录阻塞。
2. **核对契约和实际调用。** 固定源码把每个 owner 的四条 stream 表示为 `(offset,width)`，物理 head stride 允许大于有效范围。KV 内核按 head stride 加 K/V 偏移，以 head dim 为界；Triton 输出路径有 stream 掩码，Hopper fused 路径按 streamOffset、streamWidth 与 head stride 寻址。实际 P/D 各导出 TP rank、local heads、owner、四路范围、物理 view；在诊断请求按 PRELUDE/CORE depth/CODA、prefill/decode 记录 Python 调用分支和 GPU kernel 名，关联输入 shape 与选路开关。元数据缺失则语义比较拒绝放行。固定源码见 [owner](native/sconv_swa_attn.py)、[KV/Triton](native/sconv.py)、[Hopper fused](native/conv_mix.cu)。
3. **干预。** 保存相同首 token 后的完整状态、块表、队列/历史、position、loop budget、RNG 和执行配置。从同一 checkpoint 独立恢复各臂；记录各自恢复前有效四路、Attention 和块表的 digest，必要时在相同 allocator 初态重放以固定映射。D 已收到全部状态、DMA 已完成、尚未进入首个 decode 时，解析本请求各组历史行。仅在独占且无别名活跃 owner 的 lease 内修改目标行，只改无效列；核对有效字、Attention 与非目标区均不变。A 原残值、B 全零、C 有限交替模式。采集最先消费被改历史的四路输出、其后层/pass 输出、五个完整 logits 和自由 token，要求逐位相等。分支退出前同步和恢复，下一臂从完整初态再运行。[局部扰动工具](history_probe.py)
4. **负对照。** 在同一历史行另改一条有效通道，选非零卷积系数对应的历史位置、避免饱和，要求有效状态检查报错，且预定最早的相关四路输出出现差异。只要求工具能在预定测点抓到干预，argmax 可能相同。无响应先排查选点或采集时序，本次扰动不足以论证语义。若 B/C 改变计算结果，保持原比较规则，追踪第一处观测差异。
5. **验收适配。** 保留每 rank 的 96 个 key、shape、dtype、group/pass、逻辑/物理页和实际映射。ref/P Attention 全宽逐位、Conv 仅四路有效列逐位，填充差异另计并留坐标。P/D 两类都全宽逐位。单独保留非目标页 canary，并用实际 descriptor 对隔离请求的目标物理字节在 READ 前源/完成后目标分段哈希或逐字节对照，报去重后覆盖范围。每项注明实际证据，完整逻辑快照不代表整页验证。现有 canary 入口限定长度 32，513 需显式扩展且先验证 backing 覆盖。独立保留五个 logits、自由生成和实际 GPU Direct 路径。任何必测项缺失均不得通过。[候选比较器](state_contract.py)
6. **边界。** 先跑 513，依次覆盖 511/512、15/16/17、63/64/65。每例记录实际 span 序列，见证请求输入 SHA 和首采样历史。每例均签状态、logits、自由生成、页表、descriptor、canary；少跑用例则明确标识覆盖范围。如果要证明残值的最后写入者，补 group 8 释放、group 0 分配及写前后指纹，键为 rank/region/physical block/generation。模型语义判定与页面来源归因分别记录。

## Gate 4 的并发和生命周期

| 测试 | 调度与观测 | 通过条件 |
|---|---|---|
| 并发波次 | C1/C4/C8 × 同长、异长、长短混合、跨 511–513 × 同时/错峰，变更输出长度。使用固定 IDs、到达种子和顺序 | 每请求 colocated 自复现、ref/P 有效、P/D 全宽、固定 history ref/PD、自由生成。保存每个 token 时间及首次分歧的 logits/层/pass/批中位置 |
| 并发分歧定位 | 先重复 colocated，再匹配 shape、顺序、padding、dispatch、块布局，然后逐项解除匹配 | 区分参考自身变动、P 已有差异、交接后首现。未解释的自由序列差异保留 FAIL。C16/C32 单列扩容配置，原 `max_num_seqs=12` |
| D 准入、取消、迟到完成 | 对提交前、确认真 IN-PROGRESS、native DONE 但调度未收到、active decode 四个窗口注入事件。原 `gate_ack` 只覆盖已完成后延迟 ACK。用观测事件驱动，未抓到真 in-flight 的试次单列 | 全部 rank 完成后才准入，DMA 完成/安全 drain 前源页和目的页不得归还。取消后迟到消息不得重新准入 |
| 超时、握手/传输失败、重复 ID、重试 | 按 request/ticket/attempt/generation 记录租约和 deadline，重放旧完成消息；给后继请求同尺寸分配并写入独立标记 | 恰好一次释放，旧完成不得命中新租约。后继对照正确，无跨请求写、挂起、泄漏 |
| 杀 P / 杀 D / 连续复用 | 在独立实例受控退出单端，分别在提交前和传输中执行，保存双方及调度器事件；确认进程终止和 DMA 安全后恢复 | 严格核对初/末活跃 transfer、句柄、block、队列、可用容量；重启后完成新请求。无法证明 drain 时不得批准同页复用 |

双端、控制目录与 worker 在同一受信部署内。诊断报告另列整页可携带旧请求的填充或其他无效位。本轮只认定被测计算和所有权约束，多租户可见性和擦除策略需独立验收。

## Gate 5 的服务对照

A 单 colocated TP1，B 两个独立 colocated TP1，以相同规则按请求编号轮转，C/D 为 TP1+TP1 的 tmpfs/NIXL。四臂协调模型、scheduler、循环深度、精度和启动参数，记录实际插件和 backend。先验证 C 可由同一基线启动，若须用历史 tmpfs commit，另报版本混杂。B、C、D 报同机两卡总吞吐和显存，A 单独解释。

固定 KV 容量实验明确每卡/每角色的实际块数与总量。等显存预算实验预注册每卡可用字节上限，记录权重、KV、额外 buffer、峰值。两组单列结果。每格预热相同输入和负载，记录 JIT 与稳态条件；正式运行关 profiler/张量采集。每预算四轮，臂顺序为 ABDC、BCAD、CDBA、DACB，同一轮的种子、样本序列、token 预算一致。固定负载为 128/128、4096/128、1024/512、混合，闭环 C1/C4/C8。时间与容量允许再测 C16/32/64。Azure trace 单独冻结到达时间及输入/输出字段，记来源、哈希、筛选与 token 化规则；缺 trace 时单独记 BLOCKED。

开放环先用 B 估计容量拐点，再用其速率的 0.25、0.5、0.75、0.9、1.0、1.1 倍对全部臂复用同一绝对到达轨迹；客户端线程数独立于目标速率。记录计划到达、真正发出、首 token、每 token、末 token、失败及超时。检查客户端排队，负载发生器饱和时单列该试次。闭环作为固定在途数测量，前一请求完成后才占用空槽。冻结 trace 与速率扫描独立于静态矩阵。

原始请求总数作失败率分母。同步报告成功/失败/超时数、成功完成请求/s、交付 token/s、TTFT/TPOT/ITL/E2E P50/P95/P99、GPU 利用率、KV 占用、P/D 排队、handoff 和传输字节。开放环延迟以计划到达为起点，同时保留从实际发出的值；记录失败请求已交付的部分 token 或明确记未知。TPOT 按请求首末 token 间隔除以生成数减一，ITL 保存每个相邻 token 的差，handoff 区分 P→D 首 token 间隔与纯控制/传输。P 采样首 token，交接优化首先影响首个跨端 ITL，TTFT 的间接变化需看 P 排队。按轮次配对报告 B↔D、C↔D 的绝对差、比值与区间；低样本 P99 标探索性，目标每重点格至少 1,000 请求并报告样本量。小样仅决定预算和饱和点。

## NIXL 专项与归因

历史 Phase A 的 32 MiB / 125.7 µs 取自 `wire.py` 的 submit 前至轮询观测 DONE 的主机时钟，排除注册及 handle 创建；是真实模型之外的连续 buffer。真实 513 的 D 日志原生字段是 `transfer_duration=35.486 ms`、`post_duration=24.045 ms`、138,412,032 B、528 descriptors；`run.py:native_stats` 从日志收集。这些已有字段本身不足以分出握手、CPU 等待和 wire time，两个 duration 也不能直接相加。32-token 两次各 24 MiB/96 descriptors，11.911/8.397 ms。重测时统一完成条件和计时边界。对应原归档 `gate3-chunk/chunk/decode.log` 第 1143 行。

| 专项 | 自变量及控制 | 必交证据 |
|---|---|---|
| A 连续传输 | 4/64/256 KiB；1/4/16/24/32/64/132/256/512 MiB。新进程冷启动全程、metadata 完成后首传、稳定热路径分别计时。冷样跨独立进程重复，热路径先预热 | 每个阶段的样本数、P50/P95、范围，实际 UCX/cuda_ipc、NVLink 同方向计数、payload 校验 |
| B 描述符与布局 | 固定 24 MiB × 1/12/24/96，132 MiB × 1/12/66/132/528；同 handle 多描述符，分别连续、单 region 离散、跨 8 region、实际 12 组/native descriptor 双侧不同物理块。先比 24 MiB 1↔96、132 MiB 1↔528，再补中间点 | 同总字节、同完成边界、同热状态；记录 requested 和 native count、段长分布、重映射、每段校验、未覆盖字节 canary。合成布局与捕获映射分栏 |
| C 控制与完成 | 给 metadata/握手、注册、descriptor ID 构建、handle 创建/复用、submit、最后一次未完成/第一次完成 poll、通知、D 调度准入和首个 decode kernel 打点 | 每个 ticket 的时间线，分别列首次与复用。统一单节点 monotonic 时基并验证跨进程偏差；GPU event/NVTX/nsys 单列诊断。重叠区间取关键路径，无可见完成点时报上下界 |
| D 多在途 | 24/132 MiB，真实 READ 深度 1/2/4/8/16/32。各请求独立源/目的、handle 和租约；记录实际同时在途峰值。拆分单 handle 多描述符、多独立 READ、批提交和并发完成 | 总字节/首提交到末完成的墙钟、单请求 P50/P95/P99、CPU 建描述符和 poll、NVLink 及 GPU 利用率、稀疏/饱和段，失败率 |
| E 真实 Inkling | 每 ticket 逐项联结模型逻辑有效状态、有效状态覆盖的不同物理页、实际 descriptor 段长之和及 native 总字节；层/组/pass/两端块号一致，处理 null 与别名 | 三种 bytes、descriptor 条数、冗余比例、READ、P/D queue、GPU busy、TTFT/ITL、handoff 关键路径，同臂无 profiler 稳态与单独 trace |
| F 计算干扰 | P/D 均空闲、仅 P 做下一请求、仅 D 做其他请求、两侧均忙，另测相同计算无 READ，对齐 shape、到达和在途深度 | 同时报告 READ 吞吐、P/D kernel 时间、HBM/NVLink 指标、重叠区间、D 尾 ITL；计数器不可用记未知 |

真实 32-token 的待验分解为 48 个 Attention 各一页、48 个 Conv 各一页。513 的待验分解为 48 × 9 个 Attention 页、48 × 2 个 Conv 页，每段 256 KiB，分别得 96/528 段及 24/132 MiB。按 513 历史导出 shape 重建的有效状态是 48 × 513 × 8 × 256 × 2 + 48 × 3 × 8 × 832 × 2 = 102,776,832 B，含 Conv 尾部的逻辑快照为 103,219,200 B。逐段用 ticket、两端块表、分组、实际指针偏移和长度核对数量，与 native telemetry 对账；相乘吻合只构成可证伪预测。将裁剪节省的字节与增加的 pack/unpack、临时显存、descriptor 及同步成本一并计算。

## 优化决策、归档与四卡扩展

1. **是否异常 / 是否 GPU 数据面。** 等字节、等布局和等时间边界的 A/B 与 C 比对。无法单独观测的 GPU wire time 标未知。
2. **descriptor、控制面、scheduler 各占多少。** 按每个 ticket 取关键路径上不重叠的构建、post、poll、通知、准入与 decode 等待。若差距主要在提交或完成后，优先验证相应单点的小改动。
3. **是否有显著冗余。** 用 E 的三类 bytes；原始和可合并/裁剪的映射回放成对比较。检查额外复制、状态过期和页复用风险。
4. **能否改善服务。** 报可消除的毫秒数、占 handoff/首跨端 ITL/E2E 的比例、P 排队与 TTFT、同失败率下服务吞吐/尾延迟。去除一个可观测区间提供乐观上界，不能代替服务 A/B。
5. **选哪 1–3 项 / 哪些暂缓 / 是否提 PR。** 按证据分「必须修复、已证实值得优化、待实验、当前不值得」。候选包括 descriptor 缓存/合并、注册或 handle 复用、完成通知、批量与在途深度、紧凑传输、backpressure 及通信计算调度。逐项填绝对收益区间、CPU/GPU 开销、兼容性、租约和回退风险。缺配对数据时保留未验证，可选方向数为零。
6. **四卡下一步。** 双卡基线完成后再规划 P(TP2)+D(TP2)；同测单 TP2、双 TP2、TP4、TP2+TP2 tmpfs/NIXL。按 rank 动态提取四路宽度、分片和 descriptor；全 rank barrier、单 rank 晚到/取消/失败、NCCL 与 NIXL 干扰及等四卡预算分开验收。

每项状态使用 PASS / FAIL / BLOCKED / SKIP，证据注明已验证、推测、未验证。正式数据到位后输出 `GATE3-FINAL-REPORT.md`、`PADDING-SEMANTICS.md`、`GATE4-LIFECYCLE.md`、`CORRECTNESS-MATRIX.json` 及三方原始张量与 logits；性能交付 `GATE5-PERFORMANCE.md`、`NIXL-PERFORMANCE-REPORT.md`、`NIXL-LATENCY-BREAKDOWN.md`、`NIXL-DESCRIPTOR-COST.csv`、`NIXL-CONCURRENCY.csv`、`NIXL-OPTIMIZATION-DECISION.md`。每个报告链接具体配置、原始记录和可重复命令。工作区的静态矩阵用于排期，其行均为待执行。

## 现有工具、复现入口与尚待联调的接口

在分支仓库根目录使用 Python 3.11+、PyTorch 和 NumPy 运行。第一条测试覆盖有效通道单比特错误（含负零）、P/D 填充错误、Attention 全宽、真实 stride 下局部扰动及异常恢复、离散映射、失败请求分母和计时单位。第二条重算原始 96 份张量。第三、四条生成并检查补丁，均不应用于候选。

```powershell
python -m unittest discover -s round3-design -v
python round3-design/replay_gate3.py --archive /path/to/gate3-chunk-raa32H.tar.gz
python round3-design/build_witness_patch.py
git apply --check round3-design/qualification-review.patch
python round3-design/matrix.py
```

候选 [验收补丁](qualification-review.patch) 对隔离 worker 采集真实 owner、每个 span 和三方末端块表，允许对开启 canary 的单请求采其他长度。在 driver 端完成逐项记录后跑自由生成。默认 ref/P 继续全宽比较，只有通过独立 A/B/C 及负对照后才在**验收 driver**设置 `RLT_QUAL_CONV_SEMANTIC=1`。在 **D worker** 打开 `RLT_QUAL_CANARY=1`；检查实际用了候选 witness，且每例拿到 canary 文件。这个补丁只改变实验工具。捕获真实 kernel 名、验证所有物理 descriptor 字节、将扰动挂到独占 worker 和截取算子输出仍需接入并在真机检查。

[静态矩阵](run-matrix.csv) 共 465 个单元，Gate 5 闭环 384 个、NIXL A 36 个、B 25 个、D 12 个、F 8 个。A 的冷、首传、热路径可在同一次独立进程运行中采集。矩阵内 `first_after_handshake` 的合成驱动观测点是 metadata 安装后的首传，底层 lazy handshake 若没有单独见证则继续标未知。C/E 使用配对的真实请求时间线，不额外占矩阵行。开放环和 Azure trace 单列，速率由首轮容量校准产生。

下面是未来双 H100 上两个单元的运行入口，前提是用户提供新 Pod，SSD 候选和脚本版本核对无误。设置 `LAB` 为设计工具的实际部署目录，`OUT` 为本次新建的结果目录。单 READ 驱动导入候选自带的 `wire.py`，只控制合成布局。冷启动字段包含建进程、测试 buffer 和元数据，原生计数、主机计时分别落 JSONL。校验真实映射和服务性能时另行运行原生 worker。用 UCX 协议日志、NVLink 计数验证实际选路。

```bash
source /opt/rlt-runtime/scripts/bootstrap.sh
H=/opt/rlt-runtime/repos/rlt-pd-nixl/examples/inkling_pd
export UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp UCX_NET_DEVICES=lo UCX_PROTO_ENABLE=y
export UCX_PROTO_INFO=y UCX_LOG_LEVEL=info UCX_RCACHE_MAX_UNRELEASED=1024
python "$LAB/nixl_case.py" --harness "$H/h100" --kib 24576 --count 96 --regions 8 --gaps --remap --out "$OUT/layout-24m-96.jsonl"
python "$LAB/descriptor_cost.py" "$OUT/layout-24m-96.jsonl" > "$OUT/descriptor-cost.csv"
```

[服务负载工具](service_case.py) 复用候选 `bench.run_one`。下例在已启动的对应 D 臂服务上运行，`P_URL`、`D_URL` 和 `LEASE_ROOT` 须与两个服务的实际参数一致。Gate 4 可指定 `--shape boundary` 及固定请求数，按 index 比较不同臂 token。正式 Gate 5 同时需要独立采集服务端 GPU、队列、KV 和 NIXL telemetry。下例的 32 个请求仅供单元联通性检查。

```bash
python "$LAB/service_case.py" --harness "$H" --arm D --p "$P_URL" --d "$D_URL" --root "$LEASE_ROOT" --shape mixed --workers 8 --requests 32 --out "$OUT/d-mixed-c8.jsonl"
python "$LAB/service_report.py" "$OUT/d-mixed-c8.jsonl"
```

开放环加 `--rate <每秒到达数>`，各臂复用相同 seed、shape 和请求数。服务摘要中 `completed_output_tokens_s` 仅计成功请求输出；失败请求已交付的部分 token 在现有 bench 异常路径记为未知。真实 in-flight 故障、子进程失效后的 drain、模型实际 12 组映射回放、D 多在途和 F 混部仍是待联调用例。现有驱动只实测过 CPU 配置、合成调度及原始张量回放，未获得新 GPU 测量。
