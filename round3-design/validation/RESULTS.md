# 第三轮离线验证记录

本页记录审查提交 `395a475` 的历史设计和检查命令。独立验收候选已应用该补丁，当前入口与待验证能力见[统一执行器](../../examples/inkling_pd/h100/QUALIFICATION-RUNNER.md)。

候选基线为 `952f113e6d1c4d4090db0106ebac13e62944751b`，原生 vLLM 固定于 `6b013f57739fd3d7d3d009921b5391b27825cc49`。本次发布前在 Windows 上使用 Python 3.12.9、PyTorch 2.6.0+cpu 和 NumPy 2.2.4 重新运行了以下检查。

| 实际执行的检查 | 结果 |
|---|---|
| CPU 单元测试 | 7/7 通过。[逐项输出](cpu-tests.txt) |
| 从已校验原包直接读取 96 个状态名的 ref/P/D 三方快照 | ref/P 有效部分 0 个 BF16 字不同，填充部分 24,576 个字不同；P/D 全宽 0 个字不同。[回放输出](gate3-replay.json) |
| 重新生成验收补丁 | 与发布的补丁逐字节相同；对固定候选的原文件执行 `git apply --check` 通过 |
| 重新生成调度矩阵 | 与发布文件逐字节相同，共 465 个待执行单元 |

原始 513-token H100 Gate 3 保留 **FAIL**，该次自由生成对照未执行。第三轮 H100 扰动、生命周期、性能验收和新 NIXL 微基准均待真机执行。验收改动以候选 patch 交付。

## 复现

在本分支的仓库根目录执行。历史回放需要原始归档；对应模型配置已随分支保存。脚本先校验原包及配置散列，再读取张量。

```bash
python -m unittest discover -s round3-design -v
python round3-design/replay_gate3.py --archive /path/to/gate3-chunk-raa32H.tar.gz
python round3-design/build_witness_patch.py
git apply --check round3-design/qualification-review.patch
python round3-design/matrix.py
git diff --exit-code -- round3-design/qualification-review.patch round3-design/run-matrix.csv
```

- 原包 `gate3-chunk-raa32H.tar.gz`，254,007,229 字节，SHA-256 `9328d3d8222770fae1499fc128e4003af6f3a90fe7b64865b065e1d06165c873`。
- [历史模型配置](model-config.json) SHA-256 `89650f69a824ff354a3d70476c6eb6e09162ed0f5515d9f6e5f5953a44e87ed7`。
- [实验调度及 GPU 通过条件](../H100-ROUND3-PLAN.md) · [发布文件 SHA-256](../SHA256SUMS)
