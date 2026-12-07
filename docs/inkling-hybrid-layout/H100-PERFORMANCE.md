# H100 模型性能

Gate 5 状态为 SKIP，前置 Gate 1–4 的修复版 H100 结果尚未取得。当前没有端到端 NIXL 带宽、TTFT、TPOT、ITL 或模型吞吐数据。历史 Phase A 的 266.94 GB/s 适用于其 32 MiB 微基准。

验收后使用 perf-two，分别测一个 colocated TP1、两个独立 colocated TP1、tmpfs P1+D1、NIXL P1+D1。固定三循环 BF16 greedy、相同种子和 prompt token，覆盖 128/128、4096/128、1024/512 及混合负载。每个测例三轮，关闭 Nsight 和正确性探针。保留每次请求和逐轮原始 JSONL、两端服务日志、GPU 采样和 vmstat。双 colocated 和两种 PD 为等双卡预算。客户端首 P token 到首 D token 间隔包括首次 decode，不等同于 native READ latency。原生遥测报告 READ 时间、字节及描述符数，tmpfs 分开保存 export/import，汇总只计单向载荷。正式运行需核对样本是否完整，并把通信路径证据关联到相同配置。
