# 双 H100 验收执行器

入口为 `examples/inkling_pd/h100/qualification.py`。运行代码基线是 `952f113`，工具沿用已审查的 `395a475`。原 513-token Gate 3 保留 **FAIL**，自由生成当时未执行。当前硬件资格为 **待验证**。

## 启动和续跑

在已恢复的 H100 Pod 上激活 SSD 上的原 Python 环境、模型和已验证的生产插件。启动器使用当前解释器与 PATH 上的 `vllm-rlt`，需来自同一恢复环境。示例中的结果目录由执行器创建，留在网络卷。

```bash
source /opt/rlt-runtime/scripts/bootstrap.sh
export MODEL_DIR=/opt/rlt-runtime/models/inkling-mini-varloop
Q=examples/inkling_pd/h100/qualification.py
OUT=/workspace/results/h100-round3-run1
python "$Q" gate3 --out "$OUT" --dry-run
python "$Q" gate3 --out "$OUT"
python "$Q" gate4 --out "$OUT"
python "$Q" gate5 --out "$OUT" --profile Core
python "$Q" nixl --out "$OUT" --profile NIXL-diagnostic
```

重复执行同一条命令会复核已通过单元的产物摘要，为失败、缺失或被改动的单元创建新 attempt。每个结果目录一次只允许一个 runner。各阶段共用版本与环境指纹，并校验前置阶段。改变请求数、预算或阶段计划需新目录。若要在另一次独立验收中选 Full，将 Gate 5 命令换为 `--profile Full`。Ctrl-C/SIGTERM 会退出服务上下文，保留已提交单元。整机崩溃后尚未提交的单元会重跑；端口已被占用时启动器报错，需核实旧服务身份。

每个阶段写入 `<gate>.json`、`<gate>-plan.json`、`<gate>-budget.json`。预算根据已通过的同类单元墙钟中位数更新，同时给出未校准单元数。硬件与 mock 使用不同冻结指纹。Core 默认每个合成窗口 32 个请求，重点尾延迟测量可用 `--requests N`，同一次验收的各命令须保持一致。

## Gate 3

- 四个独立启动的 513-token 分支分别使用原残值、全零、有限模式、有效通道负对照。D 首次准入前核对 native submit/DONE、完成回执、空闲 handle 和调度器 lease。诊断每次只准一个请求，默认每张卡的 KV 池上限为 2 GiB。
- D 在首次交接 token 的 PRELUDE、CORE、CODA 的实际 worker 调用中扰动历史行，按 owner 的 stream_ranges 取通道。在同步上下文中记录算子输出原始字节、shape、dtype、摘要，然后恢复历史行。负对照必须命中观测输出，未捕获到必需阶段输出会阻塞验收。
- 每个分支保存调用轨迹、实际 span、三方块表、固定或自然历史的完整 logits、自由生成结果、两端目标整页哈希及非目标 canary。验收比较实际提交给 NIXL 的双端 descriptor ID 和字节数。四臂证据一致且负对照有效才能使用 Conv 语义比较；P/D 始终全宽比较。
- 正式边界采集为 513、511/512、15/16/17、63/64/65 和 32。最后一项还为 24 MiB 诊断提供真实页映射。若独立实例的初始物理块表发生变化，扰动对照会报告 BLOCKED，需诊断分配重放。

## Gate 4

运行原 C1/C4/C8 并发对照、故障票据、active decode 取消、ACK 延迟和独立的真实在途取消。另测 max_tokens=1 后的孤立源端状态回收。每组检查后继请求与 colocated token、worker 原生句柄/收发队列、scheduler 的申请/退休/释放事件。诊断 scheduler 在实际分配回调上维护物理块 generation，在释放最后引用时检查活动租约。生产 scheduler 实现保留原样。

真实取消会等待原生 API 返回 `PROC` 才关闭客户端，要求在调度器收到取消后还能观测到同一请求的 `PROC`。每次全新票据，最多三次，若均未命中则记 BLOCKED。仅延迟 DONE 的 ACK 无法通过此项。

## Gate 5 与通信诊断

- Core 的 126 个单元包括 B/C/D × 三种负载 × C1/C4/C8 × 三轮的 81 个基础窗口、9 个固定 KV 窗口、9 个 Azure 窗口和 27 个开放环窗口。前两轮同配置可复用服务，第三轮独立启动。Full 保留原 384 个闭环窗口。模型预热与服务启动均由 runner 管理。
- Azure 使用固定提交中的前 32 条符合长度上限的真实到达时间与输入/输出长度，token 内容按统一规则构造。[原始数据](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/data/AzureLLMInferenceTrace_conv.csv)
- 开放环以 B 臂短负载 C8 的实测速率中位数为基准，跨臂复用 0.5、1.0、1.1 倍到达计划。客户端保存计划到达、提交、实际发起、排队和完成；`joined.json` 按 ticket、P/D request ID 和 native transfer ID 关联事件。通信量来自原生 telemetry。
- NIXL 档位的 20 个单元覆盖 24 MiB 的 1/96 与 132 MiB 的 1/528，连续、单 region 离散、8 region 离散和两次 Gate 3 留下的 12 组真实映射，以及新建/复用 handle。捕获映射保留原端点的 descriptor 顺序和各 region 内相对位移，在诊断进程的独立缓冲区中重放。无真实映射时可先执行合成对照，映射项保留 BLOCKED。所有单元用同一主机 submit→观测 DONE 窗口；`nixl-pairs.json` 保存与单描述符热路径的配对结果。
- NIXL v1.5.2 在 postXferReq 入口重启句柄计时器。postDuration 记录 post 返回前的耗时，异步 xferDuration 记录随后观测完成时同一计时器的总耗时，同步完成时二者相等。固定 vLLM 将微秒除以 1e6 写入秒制 stats。CPU 描述符构建、handle 创建、submit、完成观测、P 通知及 D 准入另有时间戳。该口径不能单独分离 GPU wire time。[NIXL 计时源码](https://github.com/ai-dynamo/nixl/blob/v1.5.2/src/core/nixl_agent.cpp)
- 正式服务测量带轻量 scheduler/worker 事件采集，计时仍含这部分开销；服务日志在本地临时目录写入，正常关闭后归档。当前版本尚未量化采集本身的尾延迟影响。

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
