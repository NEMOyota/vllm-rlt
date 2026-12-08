# 双 H100 验收执行器

入口为 `examples/inkling_pd/h100/qualification.py`。运行代码基线是 `952f113`，本次定向检查以工具提交 `1002783` 为基线。原 513-token Gate 3 保留 **FAIL**，自由生成当时未执行。当前硬件资格为 **待验证**。

## 启动和续跑

在已恢复的 H100 Pod 上激活 SSD 上的原 Python 环境、模型和已验证的生产插件。启动器使用当前解释器与 PATH 上的 `vllm-rlt`，需来自同一恢复环境。示例中的结果目录由执行器创建，留在网络卷。

```bash
source /opt/rlt-runtime/scripts/bootstrap.sh
export MODEL_DIR=/opt/rlt-runtime/models/inkling-mini-varloop
Q="$PWD/examples/inkling_pd/h100/qualification.py"
q() { /opt/rlt-runtime/scripts/select-rlt.sh pd-nixl python "$Q" "$@"; }
OUT=/workspace/results/h100-round3-run1
q startup --out "$OUT" --dry-run
q startup --out "$OUT"
q gate3 --out "$OUT"
q gate4 --out "$OUT"
q native-startup --out "$OUT"
q gate5 --out "$OUT" --profile Core
q gate5-reference --out "$OUT"
q audit-pair --out "$OUT"
q nixl --out "$OUT" --profile NIXL-diagnostic
```

重复执行同一条命令会复核已通过单元的产物摘要，为失败、缺失或被改动的单元创建新 attempt。每个结果目录一次只允许一个 runner。各阶段共用版本与环境指纹，并校验前置阶段。改变请求数、预算或阶段计划需新目录。若要在另一次独立验收中选 Full，将 Gate 5 命令换为 `--profile Full`。Ctrl-C/SIGTERM 会退出服务上下文，保留已提交单元。整机崩溃后尚未提交的单元会重跑；端口已被占用时启动器报错，需核实旧服务身份。

每个阶段写入 `<gate>.json`、`<gate>-plan.json`、`<gate>-budget.json`。预算根据已通过的同类单元墙钟中位数更新，同时给出未校准单元数。硬件与 mock 使用不同冻结指纹。Core 默认每个合成窗口 32 个请求，重点尾延迟测量可用 `--requests N`，同一次验收的各命令须保持一致。

## 双 H100 的首次启动

`startup` 单独启动 P(TP1)+D(TP1)，分别计时至健康检查通过。从实际 worker 读取两端 96 个逻辑视图、12 个组和 8 个 region 的注册映射，保存 scheduler 选项、Observer 返回的原生 worker/API 类型及资源配置。一次 32-token 提示生成两个 token，与 colocated 样本逐 token 比较。以该票据关联 P/D 请求、原生 submit、DONE 和 telemetry。归档 D 端 UCX GPU READ 的 cuda_ipc 协议表、传输前后的 NVLink 双向原始计数，以及每角色的 `ready_seconds`。缺少路径证据时结果为 BLOCKED。链路计数属于整机，首轮使用空闲独占节点。首次运行前无法给出实测启动时间。

## Gate 3

- 四个独立启动的 513-token 分支分别使用原残值、全零、有限模式、有效通道负对照。D 首次准入前核对 native submit/DONE、完成回执、空闲 handle 和调度器 lease。诊断每次只准一个请求，默认每张卡的 KV 池上限为 2 GiB。
- D 在首次交接 token 的 PRELUDE、CORE、CODA 的实际 worker 调用中扰动历史行，按 owner 的 stream_ranges 取通道。在同步上下文中记录算子输出原始字节、shape、dtype、摘要，然后恢复历史行。按实际顺序检查 Prelude、Core pass 0/1/2、Coda。6 个 Prelude 层、每轮 12 个 Core 层和 6 个 Coda 层一共对应 48 个 layer/pass owner。每个 owner 均须覆盖 K、V、Attention 输出、MLP 输出四个消费者和对应算子输出，共 192 项。K/V 取自融合 prologue 当步写入的实际 slot。缺失消费者、错误 owner、缺少输出或负对照未命中都会阻止放行。
- 每个分支保存调用轨迹、实际 span、三方块表、固定或自然历史的完整 logits、自由生成结果、两端目标整页哈希及非目标 canary。对每个实际后备存储按字节偏移取整页及其补集。别名共享同一存储摘要，包含未选中页、空页、间隙及尾部。排除集合须等于实际目标 descriptor 集，验收同时比较提交给 NIXL 的双端 descriptor 配对及 telemetry 字节数。四臂证据一致且负对照有效才能使用 Conv 语义比较；P/D 始终全宽比较。
- 正式边界采集为 513、511/512、15/16/17、63/64/65 和 32。最后一项还为 24 MiB 诊断提供真实页映射。若独立实例的初始物理块表发生变化，扰动对照会报告 BLOCKED，需诊断分配重放。

## Gate 4

运行原 C1/C4/C8 并发对照、故障票据、active decode 取消、ACK 延迟和独立的真实在途取消。另测 max_tokens=1 后的孤立源端状态回收。每组检查后继请求与 colocated token、worker 原生句柄/收发队列、scheduler 的申请/退休/释放事件。诊断 scheduler 在实际分配回调上维护物理块 generation，在释放最后引用时检查活动租约。生产 scheduler 实现保留原样。

真实取消会等待原生 API 返回 `PROC` 才关闭客户端，要求在调度器收到取消后还能观测到同一请求的 `PROC`。每次使用全新票据及绑定到实际请求 ID 的关闭信号。先做三次 513 token；未命中才依次尝试 2048、4096 token。仍未观测到取消后的原生 PROC 则记 BLOCKED。各次长度和结果见 `inflight-attempts.json`。仅延迟 DONE 的 ACK 无法通过此项。

如果 C1/C4/C8 自由生成出现分歧，在同一输出目录运行 `q history --out "$OUT"`。它核对失败 attempt 的原始 SHA-256，为分歧并发度重放原 prompt 顺序和每条参考 token history，比较所有已提交位置的完整 logits 摘要，保存首个不同位置、请求、实际 batch 组合与物理宽度。两次调度的实际 batch 可能不同。此入口定位到请求和 token 位置，算子根因需要进一步比对。原 Gate 4 保留 FAIL，Gate 5 继续等待。

## Gate 5 与通信诊断

- Core 的 168 个单元包括 B/C/D/E × 三种负载 × C1/C4/C8 × 三轮的 108 个基础窗口、12 个固定 KV 窗口、12 个 Azure 窗口和 36 个开放环窗口。前两轮同配置可复用服务，第三轮独立启动。原 Full 计划保留 384 个闭环窗口。V2 的 A 单卡参考可单独运行。模型预热与服务启动均由 runner 管理。
- E 在 GPU 0/1 分别运行原生 vLLM Prefill TP1 和 Decode TP1，两端禁用插件，使用原生 NixlConnector。与 D 共用模型、三轮 Core pass、工作负载、资源预算和窗口计时。P 返回的原生交接参数随原 prompt 发送给 D，D 生成所有用户可见 token。每个窗口的 `summary.json` 中，`completed_output_tokens_s` 为成功请求的实际输出 token 数除以从发起窗口到最后一个请求完成的墙钟秒数。这个口径包含 P、交接、排队和 D。启动参数、原生 worker 身份和 D 端 READ 计数及字节增量随结果归档。READ 证据不足的窗口记为 BLOCKED。
- Azure 使用固定提交中的前 32 条符合长度上限的真实到达时间与输入/输出长度，token 内容按统一规则构造。[原始数据](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/data/AzureLLMInferenceTrace_conv.csv)
- 开放环以 B 臂短负载 C8 的实测速率中位数为基准，跨臂复用 0.5、1.0、1.1 倍到达计划。客户端保存计划到达、提交、实际发起、排队和完成。配对诊断的 ON 轮另写 `joined.json`，按 ticket、P/D request ID 和 native transfer ID 关联原生 telemetry。
- NIXL 档位的 20 个单元覆盖 24 MiB 的 1/96 与 132 MiB 的 1/528，连续、单 region 离散、8 region 离散和两次 Gate 3 留下的 12 组真实映射，以及新建/复用 handle。捕获映射保留原端点的 descriptor 顺序和各 region 内相对位移，在诊断进程的独立缓冲区中重放。无真实映射时可先执行合成对照，映射项保留 BLOCKED。所有单元用同一主机 submit→观测 DONE 窗口；`nixl-pairs.json` 保存与单描述符热路径的配对结果。
- NIXL v1.5.2 在 postXferReq 入口重启句柄计时器。postDuration 记录 post 返回前的耗时，异步 xferDuration 记录随后观测完成时同一计时器的总耗时，同步完成时二者相等。固定 vLLM 将微秒除以 1e6 写入秒制 stats。CPU 描述符构建、handle 创建、submit、完成观测、P 通知及 D 准入另有时间戳。该口径不能单独分离 GPU wire time。[NIXL 计时源码](https://github.com/ai-dynamo/nixl/blob/v1.5.2/src/core/nixl_agent.cpp)
- 正式 B/C/D 窗口使用各自生产 scheduler，逐请求审计关闭。Observer 在空闲时报告配置。独立 `audit-pair` 运行两个 D 窗口，short C4 各一次，分别独立启动并使用相同预热、实际容量及请求计划。输出两轮吞吐、TTFT/TPOT/ITL 分位数、吞吐比及生成 token 一致性。单对窗口用于估计观测开销，不具有三轮正式测量的统计意义。
- 固定 KV 对照默认每个角色请求 8 GiB，并验证 extensible KV 已关闭。每角色保存实际 block 数、运行时 token 容量、按实际后备存储去重的显存字节数、组内层名、页宽、块宽、manager 和 GPU 编号；原组继续核对固定容量是否一致。E 保存实际组布局和有效容量，并使用与 D 相同的每卡预算。
- 每个共享实例关闭后，将启动 argv、GPU 采样、P/D 原始服务日志、资源、预热和已启用的原始事件日志归档，以 SHA-256 封存。每个依赖窗口同时引用实例摘要。缺少封存记录或文件损坏时，共享该实例的所有窗口都重新执行，旧 attempt 保留。升级本次工具需新的输出目录。

## 测试与待验证能力

```bash
python -m unittest discover -s round3-design -v
python -m unittest discover -s examples/inkling_pd/h100 -p test_qualification.py -v
python examples/inkling_pd/h100/qualification.py gate3 --mock --out /tmp/rlt-qual-mock
python examples/inkling_pd/h100/qualification.py gate4 --mock --out /tmp/rlt-qual-mock
python examples/inkling_pd/h100/qualification.py gate5 --mock --out /tmp/rlt-qual-mock
```

Mock 模式只执行任务编排，独立的集成测试才模拟 worker 读状态、页映射、合成 CPU 张量、算子输出、故障与语义放行。nemo-server 的测试使用无网络、无 GPU 的独立容器。该机和 Windows 的测试均不能签发 H100 验收结果。

尚需 H100 联调的项目包括实际算子调用覆盖、真实事件取消窗口、首次整页 descriptor 映射、服务注册/回收、NVLink 选路及实际性能。设备拓扑与 native UCX backend 可检查，逐个真实 READ 的 NVLink 计数归因尚未自动化。多在途深度和计算通信干扰留待 20 个优先单元和服务数据决定。当前没有真实 H100 时间预算数值。
