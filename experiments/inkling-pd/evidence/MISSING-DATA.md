# 缺项及不能还原的指标

| 项目 | 当前材料及标记 |
|---|---|
| tmpfs 分段成本 | rank export/import 整段有计时；D2H、CPU 连续化、safetensors 编解码、tmpfs 读写、H2D 没有独立配对时间戳，逐项 N/A。 |
| 服务内部全交接 wall | 未找到统一的“源状态提交→目标状态可执行”同钟打点。client T0→T1 含请求往返、排队和 decode；原生 D 没有相同首 token 暴露语义。 |
| NIXL 注册及握手 | 已有共享 region map、register 开始日志及服务 ready 总时间。可归因的逐 rank 注册及握手耗时 N/A。3080 PCIe wire 计数 N/A。 |
| 原生 D 的逐 READ | 正式窗口有 Prometheus 次数、字节与时间之和。各 READ 的时间、提交 pair 与 segment 分布 N/A；两次独立原生冒烟可取单次时间。 |
| RTX 3080 原生 E 的 ITL | 使用非流式 P/D 请求，缺少逐 token 流式事件。TTFT 是 P 响应时间，TPOT 从客户端 TTFT 与 E2E 推导。E 的 vLLM 精确 Git SHA 未由运行日志直接锁定，保留版本及镜像摘要。 |
| 容量与利用率 | 3080 提供对应服务 KV tokens；未按窗口重新观测容量，缺少统一的 3080 每卡利用率与物理块计数。H100 提供冻结/ready snapshot 与各窗 GPU 样本，单卡 A 的空闲 GPU 不计入预算。 |
| 正确性 | 限定 B2 语义放行不能推广到三臂 Matched。H100 真正在途取消、注册代次切换后继 READ、4 卡 NIXL 与任意并发下生成等价仍缺实机证据。 |
| 额外性能矩阵 | 四卡 H100 P2+D2、完整 126/168/384 窗未找到完成记录。Lite 缺 Azure/open-loop/固定 KV 的正式对照。探索矩阵 63 个窗口 NOT_RUN。 |
| 统计范围 | 原始 RLT 3080 多数为单轮，一波 C 请求，原生 E 每窗 8 请求；H100 每格 2 轮。不提供置信区间或严格纯传输加速比。代码对当前上游的合并与回归未执行。 |
