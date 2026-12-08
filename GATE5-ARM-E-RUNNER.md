# Gate 5 V2 · 双 H100 执行

从本提交仓库根目录运行。激活 Pod 本地 SSD 上此前验证的环境和模型。选一个全新的 V2 结果目录，下列命令在同一 shell 执行。已有硬件结果目录只作为输入。

```bash
source /opt/rlt-runtime/scripts/bootstrap.sh
export MODEL_DIR=/opt/rlt-runtime/models/inkling-mini-varloop
Q="$PWD/examples/inkling_pd/h100/qualification.py"
q() { /opt/rlt-runtime/scripts/select-rlt.sh pd-nixl python "$Q" "$@"; }
OUT=$(mktemp -d /workspace/results/gate5-v2.XXXXXX)
q gate5 --profile Core --out "$OUT" --dry-run > "$OUT/core-dry-run.json"
q native-startup --out "$OUT"
```

先查看 `native-startup.json`、两端原生身份与资源、启动日志、`request.json` 和 `native-read.json`。启动检查只发一个 128/8 请求，要求 D 完整生成 8 个 token，并观察到完成 READ 的计数、时间和正字节增量。缺少证据时查看单元的 `error.txt` 和两端日志，保留真实状态。调度器会在启动全矩阵前核验该 smoke 的完整性。

下列命令的 `PRIOR` 必须指向**实际通过且能回读原始文件**的 Gate 3/4 验收目录，工具接受本版本或基线 7781f7c 的冻结工具指纹。校验沿用原阶段规则。两个目录的模式、模型、生产基线与资源预算须兼容。已有合格证据可直接复用。缺失或失败的前置项仍需在实验记录中注明。如 Gate 3/4 已在同一 V2 结果目录通过，省略 `--prior-qualification`。

```bash
: "${PRIOR:?请先设置为已有 Gate 3/4 验收目录}"
q gate5 --profile Core --out "$OUT" --prior-qualification "$PRIOR" &&
q gate5-reference --out "$OUT"
```

Core 完成后生成 `gate5-comparison.md` 和 `gate5-comparison.json`。单卡 A 参考完成后自动更新。重复运行同一条命令可续跑。查看未完成或失败的窗口时，可独立重建报告。

```bash
/opt/rlt-runtime/scripts/select-rlt.sh pd-nixl python examples/inkling_pd/h100/gate5_compare.py "$OUT"
```

JSON 包含每个窗口的状态、失败数、吞吐、请求速率、尾延迟、按 GPU 统计的利用率与显存、实际容量、NIXL 指标及成对比值。空 GPU 采样、中断或未取得的指标保留为缺项。原始请求、指标和实例证据保存在对应窗口/服务目录。Mock 结果不参与速度对比。
