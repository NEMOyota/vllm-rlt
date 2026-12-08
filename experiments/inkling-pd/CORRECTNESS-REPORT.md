# 已有正确性与稳定性证据

commit 列中采集工具和生产修订分别注明。表中样本单位按各自测试目标；多个版本重复的样本不累加。CPU PASS 只代表已执行部分，跳过项保留在 observed。

| 目标 | 硬件/TP | 样本 | 结果 | 判定 |
|---|---|---|---|---|
| 单请求 / 三循环 / 32、513 跨 chunk | RTX3080 2+2 | 768 | 768/768；两种长度、每侧 2 ranks 各 96 | PASS |
| 同历史完整 logits 与自由序列 | RTX3080 2+2 | 20 | 20/20（含 rank 副本）；两条自由序列匹配 | PASS |
| 缺失与截断分片 | RTX3080 2+2 | 2 | 分别 HTTP 400/500；后继新传输成功 | PASS |
| 传输中撤销、活跃 decode 取消 | RTX3080 2+2 | 2 | 不完整票据被拒，decode 首 token 后可取消；两端队列与 KV 占用归零 | PASS |
| 连续复用 | RTX3080 2+2 | 12 | 12 次后继成功 | PASS |
| C8 两 rank 逐 owner 交接 | RTX3080 2+2 | 1536 | 1536/1536 | PASS |
| 自由序列 | RTX3080 2+2 | 39 | 32/39 相同 | FAIL |
| C8 固定历史 argmax | RTX3080 2+2 | 248/rank | 每 rank 246/248；完整匹配物理布局样本不足 | FAIL |
| CUDA IPC 逐字节 READ | H100 SXM 两卡通信微基准 | 60 | 60/60；60 PtoP，对应 NVLink 计数 | PASS |
| 原版 Short Conv 注册 | H100 SXM 1+1 | 96 | 96 views 仅 8 起址，layer.1.conv_state 重复导致退出，0 业务请求 | FAIL |
| 混合布局实机注册 | H100 SXM 1+1 | 96/端 | 两端一致：96 views / 12 group / 8 regions | PASS |
| 32-token 单请求与 logits | H100 SXM 1+1 | 96 states + 5 logits | 96/96，5/5，自由序列相同 | PASS |
| 32-token 页号重映射和 canary | H100 SXM 1+1 | 12 | 12 对；2122317824 字节前后 SHA 相同 | PASS |
| 513 跨 chunk 原始严格 | H100 SXM 1+1 | 96 | 参考→P 88/96，同轮 P→D 96/96，5 份 logits 相同，自由生成未执行 | FAIL |
| Gate 3 probe-original-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-zero-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-pattern-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-effective_control-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-511 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-512 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-15 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-16 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-17 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-63 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-64 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-65 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-32 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-original-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-zero-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-pattern-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 probe-effective_control-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-513 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-511 | H100 SXM 1+1 | 1 | PASS | PASS |
| Gate 3 boundary-512 | H100 SXM 1+1 | 1 | INTERRUPTED | INTERRUPTED |
| 错误注册代次拒绝 | H100 SXM 1+1 | 1 | 历史报告 generation descriptor accepted | FAIL |
| 修复版相同 P 真正重注册后继 READ | H100 SXM 1+1 | 0 | 无满足条件的设备侧验收 | NOT RUN |
| max_tokens=1 | H100 SXM 1+1 | 1 | [251]；transfers 为空 | PASS |
| 并发自然序列 | H100 SXM 1+1 | 8 | 请求 1/4 分歧 | FAIL |
| 真实在途取消 | H100 SXM 1+1 | 5 | 0/5 命中，不能判验收通过 | BLOCKED |
| 请求 1 handoff | H100 SXM 1+1 | 13762560 | 96 个 owner；13,762,560 字零差异 | PASS |
| 请求 4 handoff | H100 SXM 1+1 | 13762560 | 96 个 owner；13,762,560 字零差异 | PASS |
| 纯原生批次效应（请求 1） | H100 SXM 1 | 15 | 两种 C4 为 150644；C8 为 220，每配置 5 次；请求 4 在覆盖条件均 799 | PASS |
| B2 原始签名 | H100 SXM 1 | 3 | 原始 0/3，step 34 两个 padding 位不同；物理 slot 105/105 | FAIL |
| B2 限定语义签名 | CPU 回读 H100 1 | 3 | 3/3；无新增设备测量 | PASS |
| Matched 三臂严格 | H100 SXM 1 / 1+1 | 3 | 0/3；未满足前置自回放 | FAIL |
| PD 特异误差归因 | H100 SXM 1 / 1+1 | 3 | 单体、PD 各三轮自回放失败；无完整匹配几何，首个致因算子未定 | INCONCLUSIVE |
| 既有 CPU 全量回归 | CPU N/A | 739 | 539 passed，200 skipped | PASS |
| 既有 CPU 全量回归 | CPU N/A | 751 | 551 passed，200 skipped | PASS |
| 既有 CPU 全量回归 | CPU N/A | 760 | 560 passed，200 skipped | PASS |
| 既有 CPU 全量回归 | CPU N/A | 766 | 566 passed，200 skipped | PASS |
| 四卡 H100 NIXL 分片、故障、复用 | H100 SXM 2+2 | 0 | 未找到对应真机结果 | NOT RUN |

逐项的预期、源码版本、证据位置见 [data/correctness/correctness-results.csv](data/correctness/correctness-results.csv)。
