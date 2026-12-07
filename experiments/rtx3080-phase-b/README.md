# RTX 3080 上的 TP-safe Padding 全量实验

本目录保留 nemo-server 上 4 × RTX 3080 20 GB 的 Phase B 验收脚本、冻结输入和结果索引。被测代码是本分支的父提交 `75313ccb7a9b009984a991626372c8c02fad57d2`。最终运行目录是 `/home/nemo/experiments/rlt-padding-B-final.53dstg/`。服务器上的 `phase-b-review-kit.tar.gz` 与用于本次提取的副本 SHA-256 均为 `c1daf092a2eab6676ba004a56466068c7b159b776244a2f97dda57b8afff045f`。

## 审阅入口

| 评估问题 | 先读 |
| --- | --- |
| 实际启动了哪些实例，哪些对照共用实例？ | [历史调度 driver.sh](driver.sh)、[空闲卡入口 run-idle.sh](run-idle.sh)、[固定 KV 对照](fixed-kv.sh)、[补测](spare-kv.sh)、[Phase A 参考补测](spare-reference.sh) |
| 每轮发多少请求，何时计时，如何切换 A/B/C/D？ | [客户端](client-b.py)、[负载及轮序](workloads.py)、[请求回放](wave.py)、[逐轮汇总算法](aggregate.py) |
| 630 个正式测量窗口各耗时多久？启动又花了多久？ | [逐轮数据](performance-rounds.csv)、[启动时间戳](startup-windows.csv)、[性能报告](PERFORMANCE.md) |
| 正确性如何对齐，哪些条件未通过？ | [验收逻辑](acceptance.py)、[56 项判定](acceptance.json)、[正确性报告](CORRECTNESS.md)、[总报告](REPORT.md) |
| 捕获宽度、通信、显存和状态准备怎样影响结果？ | [成本分析](GRAPH-COST.md)、[成本数据库](GRAPH-COST-DATABASE.json)、[脚本及依赖说明](REPRODUCE.md) |

A 是 sparse capture，B 是 dense exact capture，C 是 sparse capture + padding，D 是 native vLLM。A/C 共用 sparse 实例并交替测量。CSV 同时覆盖 TP2 和 TP4。按 `tp / suite / case / concurrency / mode / round` 选取可比行，并保留 `arm` 区分实例。mixed、dynamic 和 Azure 回放的输入与到达方式见脚本和 [Azure 数据来源](trace-origin.md)。

## 用历史数据评估时间预算

- [逐轮 CSV](performance-rounds.csv) 含 840 行。正式轮 0、1、2 各 210 个窗口，`duration_s` 加总为 40.96 分钟。预热轮 -1 共 210 个窗口，加总为 16.04 分钟。这里的时间覆盖发出该窗口内请求至完成的服务过程。
- [启动记录](startup-windows.csv) 从服务器每个同时具有 `start`、`ready` 的子目录提取。30 个实例从脚本记录启动到健康检查通过，用时 184–225 秒，中位数 192 秒。两个时间戳列均按原始文件核对了 [SHA-256 清单](RAW-MANIFEST.tsv)。部分实例在不同 GPU 对上同时运行，估算节点占用时应按时间轴合并重叠区间。
- 整体验收还包括独立的压力长测、固定历史和张量对照、Graph 成本采样及服务切换。估算双 H100 预算时，可先筛选 TP2，数清目标方案独立启动多少次，再用 H100 实测启动时间和服务窗口耗时代入。3080 上的启动时间与 GPU 型号、镜像、Graph 捕获配置、存储位置均有关。

## 复现边界与文件核验

在独占空闲卡上运行主矩阵，请从 [run-idle.sh](run-idle.sh) 和 [REPRODUCE.md](REPRODUCE.md) 开始。需要匹配的本地 sm86 基础镜像、native 镜像、模型和 Docker GPU 环境。固定 KV、压力及其他补测另有入口。历史 [driver.sh](driver.sh) 会停启实验机上具名的旧服务，并调用该机的恢复脚本。独立 QA 步骤还引用原机 Phase A 目录里的 `qa-tools.tgz`。

此处提供 63 个历史文件，原始字节可在本目录执行 `sha256sum -c REVIEW-FILES.sha256` 核验。另附本说明和从最终运行目录导出的启动时间戳。全部验收判定中 52/56 项通过。服务器保留了约 1.3 GiB 的 `phase-b-results.tar.gz`，其中有逐请求事件、日志和张量证据。从头重算报告或运行 [verify-package.py](verify-package.py) 需要该原始包，其 SHA-256 见 [archive.sha256](archive.sha256)。历史复现说明中提到的 H100、Git bundle 和补丁包属于原始归档的其他材料。
