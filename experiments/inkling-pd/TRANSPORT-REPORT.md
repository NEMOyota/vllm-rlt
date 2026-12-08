# 通信计量口径

| CSV scope | 样本与时间界定 |
|---|---|
| rank operation | RTX 3080 的 matrix/repeat 与 H100 Lite B。每笔请求、每个 rank 各有 export/import 的字节数及耗时。export 包括 gather、GPU→CPU、连续化、Safetensors 写盘及同步；import 包括文件读取、反序列化、H2D、scatter 及同步。import 与 export 各记录同一份载荷，不累加为网络流量。 |
| client T0 to T1 | 已测 RLT 同负载 B/C 使用同一客户端观察 P 首输出至 D 首输出间隔；3080 从首个 ITL 读取。含后续请求派发、排队和 D 计算，且 P 发布可能早于客户端 T0。不能当作完整 export 起点到 import 就绪的 wall time。 |
| window totals | H100 Lite C、D 的 24 个正式 NIXL 窗。C 为 D 端生产日志；D 为原生 Prometheus 增量。duration 可重叠，累加不代表墙钟时长。 |
| individual READ | Lite C 逐条 duration、bytes、post_duration、遥测段数。按连续日志序列唯一匹配每窗实测计数、累计时间及载荷，并核验各事件在窗口秒级时钟范围内。原生 D 的 histogram 只能还原每窗累计和均值。 |
| diagnostic model READ | 32-token 控制两次各 24 MiB、96 段，11.911 / 8.397 ms；513-token 132 MiB、528 段、35.486 ms。开启诊断。 |
| C8 target READ geometry | Round 5 每条目标 ticket 的 96 个 owner、144 对描述符、96 个归并段、36 MiB。并行进程使用本地块映射。 |
| single-request smoke | 原生 E 启动和 Lite D 启动各一次；每次 36 MiB，4.45 与 9.847 ms。 |

同一 H100、4096/128、C8，Lite B 每请求有 304185344 字节有效张量（每个方向，TP1），C 每 READ 为 314572800 字节物理页。两个输出 token 间隔、worker 内部 I/O、native READ 是三个不同的计时范围。正式比较见 [H100 端到端数据](data/h100/h100-lite-comparison.csv)。未计算 tmpfs/NIXL 的纯传输加速比。

微基准独立文件 [data/transport/transport-microbenchmark.csv](data/transport/transport-microbenchmark.csv)。5 种尺寸每种 2 次热身、10 次正式 READ；校验 60/60。Nsight 60 次 PtoP、516734976 字节，5 次 IPC handle open；NVLink GPU0 Tx +504625 KiB、GPU1 Rx +504624 KiB，空闲对照两者为 0。日志支持 CUDA IPC/NVLink。3080 有主机 staging 代码及双端计数，缺同口径 PCIe 链路计数器。模型表的 GB/s 如有值，仅按 payload/对应 READ duration/1e9 推导。握手、注册及 copy 子阶段缺项见 07。
