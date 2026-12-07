# H100 真机正确性状态

| Gate | 版本和状态 | 事实 |
|---|---|---|
| Phase A | 31225cf，历史 PASS（用户提供） | 60/60 次 GPU READ 逐字节一致，cuda_ipc/NVLink，32 MiB 为 266.94 GB/s。 |
| 旧 Phase B | 31225cf，历史 FAIL | 原始异常和 96 视图几何在 diag/。业务请求数 0。 |
| 1 初始化 | 修复版 BLOCKED | 由本机 Codex 在用户启动的双 H100 SXM Pod 上执行。两端分别保存实际 region/group 映射并检查 host staging。 |
| 2 单请求 | 修复版 BLOCKED | 按 short 入口运行 32-token 提示。核对真实 READ、不同物理页映射、完整非目标页哈希、96 个 P/D/colocated 状态、5 个 logits 和自然 token。复核该模型运行自己的 UCX、Nsight 和 NVLink 证据。 |
| 3 分块 | 修复版 BLOCKED | chunk 入口，513-token 提示跨 512 边界，检查同样的状态及 logits。 |
| 4 生命周期 | 修复版 BLOCKED | life 入口，记录 C1/C4/C8 对照、延迟确认、超时、取消、失败及后续服务。任一生成分歧先保存并定位。 |

当前没有修复版 H100 模型请求、GPU READ 或恢复成功记录。CPU 的描述符结果和真实模型 tmpfs 结果见 [CPU-REGRESSION.md](CPU-REGRESSION.md)。启动时选择上述修复分支，已测代码为 `86e1f89`，使用已有网络卷和 venv。见源码 H100-QUALIFICATION-PLAN.md 以及 run-volume.sh，逐 Gate 检查原始数据和进程退出状态。
