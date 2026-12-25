# GLM-5.4 Ascend · Round 0B

基于 [#308](https://github.com/InferMatrixLab/vllm-rlt/pull/308) 的
`afed1f38d1fe3ff6939da25be5570d107ddc68ec`。本轮确认目标容器内的接口、原生单机服务和重复生成结果。
全部入口都在本目录。无需安装本仓库，不改容器里的模型、worker、调度器或插件注册文件。

## 在目标容器里执行

在已经分配的单机 8 × 910B3 上使用 `quay.io/ascend/vllm-ascend:glm5.4` 或现场核实过的对应镜像。
先在宿主机确认容器所用镜像的 RepoDigest、驱动兼容性和独占分配，再在容器内执行 `npu-smi info` 核查卡况。
只用本地已准备好的 `gpuworks/GLM-5.4-w4a8-Ascend` 完整快照，优先只读挂载。请保留原有 CANN/HCCL 设置。
使用镜像原有的 Python 3.11+ 和 vLLM 环境，不要执行 `pip install -e .`。

从仓库根目录运行。`MODEL_DIR` 是容器内实际路径。`IMAGE_DIGEST` 只填现场 RepoDigest 的
`sha256:` 及 64 位十六进制值。`MODEL_REVISION` 填权重快照的提交哈希，支持 7–64 位十六进制。
取不到的标识请留空。可用 `IMAGE_CONFIG_ID` 单独记录容器对应的镜像配置 ID。镜像标签、容器 ID、本仓库 SHA 和权重目录名不能替代这些标识。

```bash
export MODEL_DIR=/实际挂载路径/GLM-5.4-w4a8-Ascend
# 从现场记录填写 IMAGE_DIGEST 和 MODEL_REVISION
bash experiments/glm54_ascend/run_native.sh --exclusive --output-root "$HOME/glm54-round0-runs"
```

输出根目录应在仓库外，建议使用持久化挂载。每次新建权限 0700 的 `RUN_DIR`。
缺省从 `ASCEND_RT_VISIBLE_DEVICES` 继承设备选择，未设置时用 `0,1,2,3,4,5,6,7`。
已有掩码必须包含 8 个不重复的编号。禁止抢占他人的设备或清理其他任务。

| 可选参数 | 用途 |
| --- | --- |
| `--dry-run` | 读取版本、文件签名、快照元数据和可获得的 npu-smi 信息。不会导入推理引擎或启动服务。 |
| `--probe-only --exclusive` | 再用两个隔离的 Python 进程检查插件、设备、两种 GLM 注册。可省略 `MODEL_DIR`。 |
| `--exclusive` | 仅限已获独占的空闲机器。除静态检查外均须指定，脚本检查本机 TCP 8078 监听、8 卡健康度、进程和 HBM 余量，拒绝指定端口 8078。容器内读数不能代替宿主机分配确认。 |
| `--port 18123` | 仅监听 127.0.0.1，发现端口占用就停。每轮用独立模型别名和临时 API key。 |
| `--startup-timeout 1800 --request-timeout 180` | 启动等待上限和 HTTP 套接字超时，单位为秒。 |
| `--plain-native` | 关闭 worker 退出探针，仅用于隔离扩展兼容性问题。即使 HTTP 成功，也会标记缺少 rank 证据。 |

默认命令已包含所有预检，只加载一次权重。空 `VLLM_PLUGINS` 单独测，失败不阻断白名单测试。
目标镜像的 `vllm/plugins/__init__.py` 会对平台与通用插件同时应用过滤，因此服务使用
`ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model`。
拒绝平台识别失败、设备数量不符、非目标模型注册或检测到 RLT 的预检结果。

## 如何理解结果

1. `env_fingerprint.py` 用 AST 读取 GLM、DampGate、SFA 和 MRv2 方法参数、继承关系及字段。
   `=?` 表示有默认值。文件哈希用于识别现场补丁。记录配置、ModelSlim 描述、tokenizer 和权重索引的
   SHA-256，按分片名与字节数生成清单摘要，检查索引指向的文件存在且非空。
   W4A8 标记只做预检。未逐字节校验全部权重，也未独立认证人工填写的两个版本标识。
2. `round0.py` 使用原生 `python3 -m vllm.entrypoints.cli.main serve`，固定 DP1、TP8、EP、
   BF16、Ascend 量化、纯文本、Eager、异步调度、分块 prefill、关闭前缀缓存。
   KV INT8、block 128、显存比例 0.96。上下文 4096、批 token 预算 2048、最大序列数 4 是诊断配置。启动参数见 `report.md`。
3. `native_smoke.py` 先验证 `/health` 和 `/v1/models`。两条公开短输入各调用一次 `/tokenize`，
   将同一组 ID 串行提交给 `/v1/completions` 三次。greedy、seed 0、最多生成 16 token、正常 EOS。
   要求输入 ID 回显一致、非空文本、计数正确、分数有限、输出 token 与停止原因和本组第一次一致。
   `--logprobs-mode raw_logits` 配合 `logprobs=1`，仅比较共同前缀中已选 token 的返回分数。
   记录最大绝对差与首个分歧位置（从 0 开始），发现分歧立即停止。未设定浮点容差。
4. `worker_probe.NativeSnapshot` 通过 vLLM 的 `--worker-extension-cls` 在原生 worker 退出前
   读取每个 rank 的模型、双 Bank 分组与来源、并行组、调度与 KV 配置、两道 gate、展开布局、RoPE 清理状态及缓冲区元数据。
   逐个比较 26/30/34/38/42/46/50 七组的存储独立性、组内四槽及 +28 对应槽的视图。
   不注册 forward hook，不读写张量内容，不记录内存地址。该结果只说明退出时的对象关系。
5. 正常完成、请求失败、超时和中断都走服务回收。先请求 API 进程退出，再清理本轮独立进程组的残留。
   结束后用 `npu-smi info` 确认资源释放。服务的 `server_exit` 与检查脚本的 `exit_code` 分开记录。

| 状态 | 脚本退出码 | 处理 |
| --- | --- | --- |
| `PASS` | 0 | 六次生成通过，版本记录和 8 rank 检查齐全，交给外网复核。 |
| `DRY_RUN` / `PROBE_ONLY` | 0 | 仅完成指定检查，`native=NOT_RUN`。 |
| `FAIL` / `INTERRUPTED` | 1 | 看 `phase`、`failure`、`diagnostics` 和本地日志。保留首次失败。 |
| `INCOMPLETE` | 2 | 生成成功，但有证据缺口或配置偏差。按 `gaps` 查明原因，不能算整轮通过。 |

本轮不测阶段 hidden、全词表 logits、七锚点毒化、1-pass、图、吞吐、TTFT、TPOT 或峰值 HBM。
串行 HTTP 墙钟时间包含冷启动后的首次请求。`npu-smi` 只提供若干时点的读数。

## 回传与故障处理

脚本结束时打印 `RETURN_FILE`、`FEEDBACK_BYTES` 和 `FEEDBACK_DIR`。现场复核敏感信息后，
只回传 `RETURN_FILE` 指向的单份 Markdown，严格小于 30,000 UTF-8 字节，不会自动上传。
下列三份文件是 `FEEDBACK_DIR` 中的分项副本，已合入同一份 Markdown。未测项使用 null、N/A 或没有对应记录。

| 文件 | 内容 |
| --- | --- |
| `env_fingerprint.md` | 小于 15,000 字节。版本、设备、插件、权重清单摘要、接口签名。 |
| `report.md` | 状态、命令模板、耗时、每次结果、首尾异常类型与受限的栈帧位置。 |
| `metrics.json` | 结构化数值、token 摘要、八个 rank 按相同结果合并、缺失 rank 与判定原因。 |

保留 `RUN_DIR` 在内网。不要发整目录、`state.json`、原始响应、日志、源码、Profile、设备进程表或环境变量。
故障时先读本地 `controller.log`、`ascend.log`、`server.log`、`http-error.log` 中存在的文件。
空白名单试验的 `empty.log` 只供对照。自动摘要有意省略异常正文及源码。
如需补充，人工脱敏后另附 3–5 条事实、复现情况、未证实推断及阻塞点。发生截断或 `omitted` 时注明。
进程已经停止且 `state.json` 存在时，可离线重新汇总。每次导出使用新目录，不会把之前的附加文件混入。

```bash
python3 -m experiments.glm54_ascend.export_feedback "$RUN_DIR"
```

允许针对本目录内导入路径、字段大小写、脚本参数的临时小修，增删合计 ≤10 行，保留修改前的报告。
仅在现场审查后附上必要的 `git diff -U0 HEAD -- experiments/glm54_ascend`。总回传含附录小于 50 KB。
遇到模型注册冲突、设备健康异常、OOM、通信卡死、数值偏差，立即停下回传。不要改镜像源码、权重、
调度、通信、量化或通过条件，也不要自动换卡、重试或继续 M1。
