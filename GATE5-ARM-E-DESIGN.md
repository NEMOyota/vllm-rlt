# Gate 5 V2 · 原生 vLLM 1P1D 对照

本实验用 D/E 比较两套软件在相同双 H100 预算下的端到端输出吞吐。D/E 同时涉及调度、模型执行和首 token 归属，吞吐差不能直接归因于 NIXL。A 使用一张卡，只作为单卡参考。

| 组 | GPU 0 | GPU 1 | 交接 |
|---|---|---|---|
| A | RLT colocated | 空闲 | 单实例 |
| B | RLT colocated | RLT colocated | 按请求分流 |
| C | RLT P | RLT D | tmpfs / Safetensors |
| D | RLT P | RLT D | RLT 编排，NIXL READ |
| E | 原生 vLLM P | 原生 vLLM D | 原生 NixlConnector READ |

## 原生执行依据

固定 vLLM 提交为 `6b013f57739fd3d7d3d009921b5391b27825cc49`。其 Inkling2LoopModel.forward 在 Prelude 后按 `num_loop_passes` 遍历 Core，每次向层传入 `pass_idx`，再运行 Coda。循环层按配置创建逐 pass 缓存。对这份模型，启动时要求 Core 为层 6–17、深度 3、独立缓存、BF16、eager。没有模型适配器。该源码证明原生模型具备三遍执行路径，真实 PD 服务仍需通过双卡冒烟。[模型执行](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/models/inkling2/nvidia/loop.py#L322-L391)

E 从原生 CLI 启动，关闭插件和 async scheduling。两端空闲时的 RPC 归档实际 ModelRunner、模型类、解析后的 Scheduler、实例化的 Connector、GPU UUID、KV 块数和有效 token 容量。正式窗口共用 D 的模型、分词输入、TP1、eager、每角色预算及预热策略。固定 KV 窗口请求每角色 8 GiB，关闭 extensible KV，报告原生布局下实际可用容量。[调度器](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/config/scheduler.py#L304-L316) · [原生 READ 连接器](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L383-L403)

客户端遵循固定版本的原生 pull proxy 协议。P 接收原始 prompt 和一个 token 的预算，响应携带 transfer params。客户端将完整回执、同一 prompt 和用户完整输出预算提交给 D。计时从客户端调度开始，首个用户可见 token 来自 D，P 的临时输出不计数。源端描述符缺失或异常时该请求立即失败。[原生示例](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L149-L253)

## 成对设计与指标

V2 的前 126 个窗口逐项保留历史顺序、标识及配置。随后追加 E 的 27 个基础、3 个固定 KV、3 个 Azure 和 9 个开放环窗口。E 和单独运行的 A 直接回读对应 D 窗口的实测请求清单，验证 SHA-256，沿用 token ID 构造、seed、并发、输出预算和计划到达时间。A 的 42 个参考窗口另记账。历史 Full 和历史产物均可独立查阅。

窗口吞吐取成功请求实际输出 token 总数除以从启动窗口到最后一个请求结束的墙钟秒数，包含失败请求占用的时间。请求失败率以计划请求数为分母。报告保留 TTFT、TPOT、E2E 和 ITL 的 P50/P95/P99 及样本数，小样本 P99 标为探索性。开放环 TTFT/E2E 包含排队。GPU 利用率与峰值显存取该窗口墙钟边界内的监控采样。NIXL 字节数和传输耗时为 D 端原生直方图的增量；耗时是各次已完成 NIXL 传输的累计时间，可能包含重叠，不等于端到端交接或链路独占时间。

对照方向为 C/B、D/C、E/D、D/B。报告逐预算、形状、并发和轮次核对实际请求清单，仅为证据完整且双方全部请求成功的配对计算比值。失败、缺测、容量差异和未执行的 A 会展示在报告中。原生 READ 计数和字节证明了交接；若要给出本次链路经过 NVLink 的结论，还需该次的链路证据。
