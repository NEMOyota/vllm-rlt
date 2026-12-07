# H100 SXM TP2 qualification for PR 257

从已有 Runpod Network Volume 恢复环境和模型到 SSD 后，解开本工具包，在工具目录执行：

```bash
bash scripts/qualify-tp2.sh --profile core
```

默认用 GPU 0、1，结果写到 `/workspace/results/h100-tp2-qualification/<UTC>-<id>/`。从网络卷启动入口时，入口先校验清单并复制测试代码到 SSD，模型和 venv 共用之前恢复的 `/opt/rlt-runtime`。不安装软件，不下载权重。两张卡必须空闲。实时前台输出给出当前区组与 Run ID；服务日志在 SSD 的 `/opt/rlt-runtime/qual-*/service/engine.log`，每次服务尝试结束时把原始数据连同失败日志复制到卷上。运行期间请保留 Pod。

```bash
bash scripts/qualify-tp2.sh --dry-run --profile full > full-plan.json
bash scripts/qualify-tp2.sh --profile full --gate performance --shared-sparse
bash scripts/qualify-tp2.sh --profile full --gate performance --kv-budget same-kv
bash scripts/qualify-tp2.sh --profile quick
bash scripts/qualify-tp2.sh --profile core --gate correctness
bash scripts/qualify-tp2.sh --profile full --gate performance --gpus 0,1 --kv-budget fixed --workload azure64 --arm A B C D
bash scripts/qualify-tp2.sh --profile core --gate performance --kv-budget roomy --roomy-blocks 12288 --roomy-bytes 16000000000
bash scripts/qualify-tp2.sh --profile core --resume /workspace/results/h100-tp2-qualification/<run-id>
bash scripts/qualify-tp2.sh --gate fail-stop --performance-run /workspace/results/h100-tp2-qualification/<completed-perf-run>
```

可选 Gate 为 preflight、tp1、correctness、performance、graph-cost、lifecycle、fail-stop。单 Gate 启动仍先预检。arm/workload/KV 过滤器只影响吞吐矩阵。续跑须使用相同 profile、Gate、过滤器、工具摘要和 GPU UUID；保留以前的失败尝试，每次执行均重新预检。默认启动超时 1,200 秒，单测试或诊断客户端超时 1,800 秒。用 `--startup-timeout` 和 `--test-timeout` 调整。总执行上限由 `--hours` 和 `--max-usd / --hourly-rate` 两者的较小值决定，默认 8 个节点小时及 70.32 美元。退出脚本后 Pod 仍由使用者停止。结果上传和进程清理需要另外预留时间。

## 交付与离线复核

- `plan.py`、`runner.py`、`service.py` 管理命令、版本、独占 GPU 锁、断点和子进程。每个服务限 loopback；诊断用的开发 RPC 只能在隔离 Pod 内使用。
- `preflight.py` 核查双向 P2P、NVLink 拓扑、NCCL all-reduce、SM90 扩展、原生版本 ID、两份候选源码文件、模型逐文件 SHA-256、实际挂载和本地软件版本。硬件与软件环境根据 Gate 0 输出判断。
- `diagnose.py`、`witness.py`、`plugin_probe.py`、`validate.py` 和 `analysis.py` 提供采样、真机临时故障 Hook、数值比较与覆盖判定。
- `history/` 来自 Phase B review kit。保留 inputs.json、Azure CSV、到达时间算法、Observer、CUDA event、逐 pass 采样、Scheduler 强制抢占、固定历史和取消工具。Docker 服务接管、旧机器路径和连续启动逻辑已移除；历史结论和 #257 运行时代码未改。Azure 来源见 history/trace-origin.md。
- `performance.py` 保存每个请求的原始 token、到达时间、失败、时延分位数和轮次；`report.py` 根据本次产物生成专项报告及英文 PR 更新草稿。运行状态和跨服务对照结果都要查看。仅完成单臂或 quick 不构成资格结论。
- `manifest/` 固定版本、环境、源码与权重摘要。运行前可在工具包目录执行 `sha256sum --quiet -c manifest/SHA256SUMS`。
- 在挂有原 H100 卷的主机执行 `bash scripts/install-volume.sh /workspace` 可按摘要持久化工具并打印启动命令。可从当前目录直接启动，持久化工具与归档结果分别操作。
- `offline/` 保存本轮本地 CPU 和 Gloo 日志、dry-run 矩阵。历史 ShareGPT 状态为 MISSING_UPSTREAM_CORPUS。
- 重跑工具测试需 Python、requests、numpy、psutil；故障控制 Mock 还依赖当前 #257、固定 vLLM 与 PyTorch。设置 `PYTHONPATH="$PWD:/path/to/pr257"` 后执行 `python -m unittest discover -s tests -v`。运行历史控制对照时保持 UTC 时区。

完整矩阵、八实例和六实例方案的启动及窗口数、独立生产复测和按历史耗时计价见 [QUALIFICATION-PLAN.md](QUALIFICATION-PLAN.md)。故障门需要本机 cuda-gdb 可对本次 rank 0 worker 附加采集活动 kernel。
