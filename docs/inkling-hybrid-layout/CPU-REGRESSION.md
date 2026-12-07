# 本地验收

| 项目 | 结果 | 证据 |
|---|---|---|
| 诊断包 SHA-256 | PASS | diag-verify.log，9/9 |
| H100 实测元数据 vs 原容量原生计划 | PASS | 96/96，view-audit.csv 和 descriptors.log |
| 原候选错误 | FAIL，已复现 | old-repro.log，model.layers.1.conv_state |
| 修复后的原生回放 | PASS | TP1、TP2 的 rank-local 分片宽度各测 LBNHC 和 LBHNC，四组 CPU 录制 READ 全通过。每组 P 的块号由低向高、D 由高向低，逐层/逐页填不同值，验证到达目标页，清除目标后检查整个 D backing 其余字节保持零。Native worker 记录器运行在单进程 CPU。 |
| 非法布局 | PASS | 同组错绑、错误偏移、错误元素步长、不同 backing、最后页越界、缺少层和 dtype 均被拒绝 |
| 插件全量 CPU 测试 | PASS / SKIP | 560 passed, 200 skipped；full.log。GPU/环境相关跳过项未计入通过 |
| 静态检查 | PASS | 仓库 Ruff，仓库配置的 20 个 Mypy 源文件，以及直接检查 worker/pd.py |
| 真实模型 tmpfs，4 × RTX 3080、P(TP2)+D(TP2) | PASS，C1 | 32/513 两组，两个 rank 均逐层 96/96 状态相同、5/5 完整 logits 相同、自由生成 token 相同。缺分片 400、损坏分片 500、取消后活跃数和 KV 占用回零，连续 12 次复用成功。使用本候选相同 SHA-256 的 worker 模块。 |
| 同次 tmpfs C8 | 部分通过 | 逐请求 P→D 读回 1536/1536 相同。与 colocated 对照，每 rank 的 D logits 完整摘要 31/248 相同，贪心选择 246/248 相同。保留差异，不能据此确定是哪一段计算或调度产生了偏差。 |

CPU 使用 PyTorch 2.15.0+cpu、固定 vLLM 源码和 Mini VarLoop checkpoint 657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2 的 config.json。原生 transport 使用 recording agent，在小容量真实分配上执行描述符字节复制；历史 26901 块布局核查使用 meta，不需要 56 GB CPU 内存。详细记录在 descriptors.log。CPU 模型配置构造期间的可选 CUDA 扩展、NIXL、torchcodec 缺失记录保留在日志中。

私有证据包的复现入口为 reproduce-cpu.sh。tmpfs-small.tgz 保存服务日志、原始结果及实验脚本；同目录服务器上的 tmpfs-witnesses.tar 保存原始张量和完整 logits，已 tar 比对和 SHA-256 复核。两个原服务恢复后均返回 token [220,16]。
