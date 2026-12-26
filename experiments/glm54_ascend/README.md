# GLM-5.4 Ascend · Round 0B、M1 Eager 与 M2 ACLGraph

**实验状态**　CPU 检查覆盖接口、阶段状态和验证工具。八卡 W4A8 对齐与性能需由内网实测。
建议首轮在已分配的空闲节点运行 `run_m1.sh --round 0B`，交回报告后再决定下一轮。
如只需原生验证，可单独使用下文的 `run_native.sh`。

## M2 一次加载验证 Decode 和定长 Prefill

宿主机入口 `one_pass_host.py --aclgraph` 合并了下文两组对照，无需再运行两个独立入口。
若直接在已分配的独占容器里运行，先设置 `MODEL_DIR`、已核实的指纹 `FP` 和仓库外的输出目录 `OUT`。

```bash
bash experiments/glm54_ascend/run_m1.sh --round aclgraph --exclusive \
  --expect-fingerprint "$FP" --output-root "$OUT" --timeout 3600
```

全程复用同一个 TP8/EP8/DP1 引擎和 KV 池。初始化时同时捕获 Decode 和 128 token Prefill 图。

1. 用短提示词测三次 64 token 解码，另测两请求命中 2 行、三请求补齐到 4 行。每卡四阶段每次应分别回放 63、7、7 次，Prefill 图计数不变。
2. 保持 Decode 图开启，测试 127 和 129 的回退，比较 128 token 的 A、B、A 输入。排空后只关 Prefill 回放，再跑相同的 A、B、A。
3. 再次排空，关闭 Decode 回放，使用第一步相同的短提示词跑 64 token Eager 对照。

一份 `feedback.md` 内分别读取 `jobs.aclgraph.decode` 和 `jobs.aclgraph.prefill`，字段与下文各自的 `comparison` 一致。
进度保存在 `aclgraph-progress.jsonl`，Prefill 阶段和逐卡快照带 `prefill_` 前缀。中途失败时保留已完成的测量，不重启引擎。
宿主机只在两组均完成且资源回收通过时打印 `ACLGRAPH=COLLECTED`。探索轮未引用 0B，内层仍为 `INCOMPLETE`，退出码 2。
对照只关闭 RLT 的阶段图回放，保留已捕获的图和引擎配置。采集完成后需单独检查输出分叉，不能替代正式精度或原生框架对照。

## M2 四阶段 Decode ACLGraph

在下文所述的独占容器内设置好 `MODEL_DIR`，从仓库根目录执行。将 `FP` 设为本机已核实的 Round 0A 指纹，`OUT` 设为仓库外的私有输出目录。

```bash
bash experiments/glm54_ascend/run_m1.sh --round decode-graph --exclusive \
  --expect-fingerprint "$FP" --output-root "$OUT" --timeout 3600
```

本轮只加载一次双轮 RLT 引擎，使用 TP8、EP8、DP1、同步调度和 `FULL_DECODE_ONLY`。
仅当每条请求都处于单 token decode，且所有 TP rank 都具备同一批次的四张图时才回放。
Prefill、混合批次和超出捕获范围的请求走 Eager。图中包含各阶段的层计算、两次 DampGate 和末尾归一化。请求状态、七个 Top-K 锚点的保存与恢复、LM head 及采样留在图外。

| 检查 | 每卡每阶段应增加的回放次数 |
|---|---|
| 单请求只生成首 token | 0 |
| 同一 `arithmetic_en` 提示词生成 64 token，重复三轮 | 每轮 63 次，批次大小为 1 |
| 三请求各生成 8 token | 7 次，补齐为 4 行 |
| 排空请求后统一关闭 RLT 图调度，再次生成 64 token | 0 |

检查 `jobs.graph.comparison`。逐 rank 的计数保存在 `graph-*-ranks.json`。所有卡计数一致且符合预期后才记为采集完成。
`wall_speedup` 取三次图模式端到端吞吐中位数除以同引擎 Eager 吞吐。耗时包含首 token 和主机观测，排除加载、捕获、预热、排空与统计 RPC。单看生成速度时优先看 `mean_decode_ms`。
`vs_graph0` 记录重复生成及 Eager 与首轮图输出的差异，首个分歧从 0 计。输出差异需要单独复核。
此轮未使用已验收的 0B，完整采集仍会返回 `INCOMPLETE`（退出码 2）。宿主机入口 `one_pass_host.py --decode-graph` 另行检查资源回收和采集结果。正式精度、原生框架性能对照、DP8 和矩阵压测需另测。

## M2 实验性定长 Prefill ACLGraph

参考 [RLT #293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) 的显式启用和跨卡协商思路。
[上游 GLM-5.4 的校验](https://github.com/vllm-project/vllm-ascend/blob/f9eaf2da6a3f4f448b98be4ca51247ea04970703/vllm_ascend/models/glm54/config.py#L227-L228) 要求 Eager 或 `FULL_DECODE_ONLY`。
本实验保留此配置，只有 RLT 为 Prefill 录制额外的四张阶段图，默认关闭。它依赖目标镜像的 MRv2、SFA、Indexer 和双 KV Bank 实现，实际设备支持与性能待验证。

在上节相同的独占环境中运行以下命令。宿主机包装器也支持 `--prefill-graph`。

```bash
bash experiments/glm54_ascend/run_m1.sh --round prefill-graph --exclusive \
  --expect-fingerprint "$FP" --output-root "$OUT" --timeout 3600
```

- 本轮显式设置 `additional_config={"rlt_ascend_prefill_tokens": 128}`。每个阶段只允许一个从位置 0 开始、恰好 128 token 的全新查询。已有上下文的续块、多请求、混合批次及其他长度保持原路径。即使 token 总数相同，Prefill 与 Decode 也有独立的图、TP 协商结果和计数器。
- 每个请求生成两步。首 token 由 Prefill 产生，第二步检查 Decode 对 KV 的消费。先预热并验证 127 和 129 各回退一次，再以两套不同的输入按 A、B、A 顺序运行。排空请求后只关闭 Prefill 回放，保持同一引擎和 Decode 图，预热后重复 A、B、A。
- 读取 `jobs.prefill.comparison`。128 的图组每卡每阶段 Prefill 回放 1 次，边界与对照组为 0，所有请求的 Decode 均为 1。两组 `first_token_ms` 的中位数计算 `ttft_speedup`，计时从调用生成接口到主机观测到第一个 token，含调度。预热和逐卡 RPC 排除在统计外。
- `same_prompt` 和 `graph_vs_eager` 分别列出组内重复及跨模式的 token 差异。采集完成仅代表回放路径及计数得到验证。若有分歧，先复核同模式重复性和 KV 写入，再考虑容量分桶。当前没有把短查询补到 128 的路径。

## 原生基线

基于 [#308](https://github.com/InferMatrixLab/vllm-rlt/pull/308) 的
`afed1f38d1fe3ff6939da25be5570d107ddc68ec`。0B 确认目标容器内的接口、原生单机服务和重复生成结果。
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
| `--plain-native` | 关闭实时 worker 探针及配套中间件，仅用于隔离扩展兼容性问题。即使 HTTP 成功，也会标记缺少 rank 证据。 |

默认命令已包含所有预检，只加载一次权重。空 `VLLM_PLUGINS` 单独测，失败不阻断白名单测试。
目标镜像的 `vllm/plugins/__init__.py` 会对平台与通用插件同时应用过滤，因此服务使用
`ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model`。
拒绝平台识别失败、设备数量不符、非目标模型注册或检测到 RLT 的预检结果。

## 八卡空闲检查

宿主机与容器共用 [npu_inventory.py](npu_inventory.py) 解析设备清单。
当前配置仅适用于 8 张 64 GiB 910B3。HDK 26.2.rc1 上实测无进程的板级 HBM 读数为
3441–3504 MiB。以已确认空闲时的上界加 256 MiB 余量，每卡最多 3760 MiB。
不能用待测机器当前的占用自动校准，也不能仅凭连续两次读数相同判断空闲。
部署到其他型号、容量或保留量明显不同的环境时，先独立核实空闲观测与模型装载需求。

任一卡超限、有进程、进程信息缺失、设备清单不全、卡型容量或健康状态异常都会拦截。
仍须确认独占，并在宿主机和容器分别检查监听。私有命名空间可能隐藏其他任务。
仅回放本地已有的成功采样时，可在仓库根目录运行以下命令，原始日志保留在内网。

```bash
python3 -I experiments/glm54_ascend/npu_inventory.py < "$RUN_DIR/npu-before.log"
```

回放只生成诊断 JSON，查看 `idle_error` 是否为 null。它不提供本次运行许可。
引擎设置 `--gpu-memory-utilization 0.96` 按运行时可用内存另行校验。
不能将其补数当成板级空闲阈值。若启动日志报告可用内存不足，检查失败摘要中的
`runtime_memory_shortfall` 和本地原始日志，不自动调低利用率。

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
4. 六次生成完成后，控制进程在本轮私有目录写一次性请求标记，再发一次带认证的 `GET /v1/models`。
   仅当该查询成功且标记存在时，`--middleware` 才调用一次引擎内部固定的 `glm54_snapshot` RPC。
   保持开发模式关闭，不增加 HTTP 路由。每个原生 worker 通过 `--worker-extension-cls`
   读取本 rank 的模型、双 Bank 分组与来源、并行组、调度与 KV 配置、两道 gate、展开布局、RoPE 清理状态及缓冲区元数据。
   逐个比较 26/30/34/38/42/46/50 七组的写入条件、存储独立性、组内四槽及 +28 对应槽的视图。
   不注册 forward hook，不读写张量内容，不记录内存地址。该结果只说明采样结束时的对象关系。
   每个 worker 原子发布自己的 `rank-N.json` 后回报实际 rank。控制进程在停服前核对 0–7
   的回执和八份记录。重复回执、缺失文件、错误的 rank 或字段校验失败均阻断后续实验。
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

若怀疑旧版退出探针晚于汇总写盘，以下命令只读复核同一轮的原始文件。
M1 的 `RUN_DIR` 在此处应指向该轮的 `0B` 子目录。输出原缺失项、当前缺失项、读取错误、
已记录内容发生变化的 rank 以及按原规则重算的缺口。不会改写旧结论、补造记录或授权后续实验。

```bash
python3 -m experiments.glm54_ascend.export_feedback --audit-workers "$RUN_DIR"
```

允许针对本目录内导入路径、字段大小写、脚本参数的临时小修，增删合计 ≤10 行，保留修改前的报告。
仅在现场审查后附上必要的 `git diff -U0 HEAD -- experiments/glm54_ascend`。总回传含附录小于 50 KB。
遇到模型注册冲突、设备健康异常、OOM、通信卡死、数值偏差，立即停下回传。不要改镜像源码、权重、
调度、通信、量化或通过条件，也不要自动换卡、重试或继续 M1。

## M1 分轮执行

将当前分支检出到独立、干净的工作树。沿用上文的独占要求、模型路径、版本变量和容器环境。
`run_m1.sh` 只运行显式指定的一轮，先检查设备和版本。`--dry-run` 只做静态清点并输出计划。
控制进程不导入 vLLM。每个实验启动新 Python 进程，RLT 子进程从本仓库的 `pyproject.toml`
读取插件入口，通过本轮私有目录注册，保留 Ascend 平台、连接器、加载器和全局补丁，
将同名模型注册入口 `ascend_model` 替换为 `rlt`。原生子进程恢复完整 Ascend 白名单。
不会安装依赖、修改 site-packages 或连接已有服务。

### 首轮只运行一次

```bash
bash experiments/glm54_ascend/run_m1.sh --round 0B --exclusive \
  --output-root "$HOME/glm54-m1-runs"
```

1. L0 加载插件，检查 NPU 数量、两种 GLM 模型注册、worker 类和阶段入口。
2. L1 在单个 NPU 上运行合成小模型，使用安装包的原生整体 forward、MRoPE、模拟层和四阶段适配器。
   检查 1/7 组索引、2048 列、单行和 129 行、可变层数、原地修改、毒化恢复、gate 输入和 MoE 调用顺序。
   不加载 W4A8 分片，不验证真实稀疏算子或 EP 通信。
3. 前两项通过后仅执行原生 0B，使用 `127.0.0.1:18123` 和上述 6 次 HTTP 请求。
   结束后服务退出。此时 RLT 尚未加载实际权重。`--round quick` 只运行 L0/L1。

可用 `--expect-fingerprint HEX` 指定 0A 的合并摘要。它覆盖 8 个源码文件的名字和哈希、
配置/分词器/量化/权重索引哈希、分片名和大小清单摘要。`identity()` 计算口径见 `m1.py`。
脚本不推断未提供的权重 revision 或镜像 digest。`--timeout` 单位为秒，默认每个离线子任务或
0B 启动阶段最多 3600 秒，HTTP 单次超时 180 秒。

**回传顶层 `RETURN_FILE`。** 每轮在独立的 `RUN_DIR` 下记录 `feedback.md`，小于 28,000 字节。
只含结构化指标和受限的错误位置。`summary.json`、子任务日志、样本、张量和 `0B/state.json` 留在内网。
退出 0 表示所选轮次通过，静态模式另标 `DRY_RUN`。退出 1 表示失败，后续任务保持 `NOT_RUN`。
若所有实测通过，只有 `image_digest` 或 `model_revision` 缺失，则退出 2，标为 `INCOMPLETE`。
缺少任一 rank、双 Bank 或锚点证据都会阻断后续运行。报告和操作员结论分开保留。

### 复核后，每次选择一项 L2 实验

`--baseline` 指向已审阅的 `RUN_DIR/0B` 子目录，单独运行 `run_native.sh` 时指向该次的 `RUN_DIR`。
复用前核对原生重复结果、8 rank、干净的 Git SHA、镜像/模型标识、包版本和文件指纹。
仅缺上述两个版本标识时，可明确加 `--allow-unpinned` 进行诊断，结果仍标记 `INCOMPLETE`。
各轮互相独立。验证 RLT 时先运行 `stages`。原生单轮实验可以在 0B 复核后单独运行。
下面的命令只会执行所选项。

```bash
BASELINE=/实际已复核的运行目录/0B
CHECK=stages
bash experiments/glm54_ascend/run_m1.sh --round "$CHECK" --exclusive \
  --baseline "$BASELINE" --output-root "$HOME/glm54-m1-runs"
```

| `CHECK` | 实验与判定 |
| --- | --- |
| `stages` | 分进程顺序加载原生与 RLT 引擎。六个输入长度为 127、128、129、2047、2048、2049，固定直接传入的 token ID，greedy 生成两步。原生每例三轮，RLT 正常与毒化各一轮。需要本地可用空间至少 60 GiB 保存逐 rank 张量。 |
| `lifecycle` | 使用同步 RLT 引擎，在 Core[0] 后逐 rank 核对七锚点，取消两个请求中的一个，检查幸存请求。复用已取消的外部 ID，强制抢占并验证计数、重算、输出、请求与状态释放、KV 用量回落。 |
| `one-pass` | 顺序加载两次原生权重，分别跑完整双轮和 `Prelude → Core[0] → Gate[0] → Coda → norm → lm_head`。两侧均为原生 Eager，独立于 RLT 的阶段调度。 |

**比较规则**　离线配置两侧都使用 TP8+EP8、DP1、Eager、INT8 KV、block 128、固定 128 个
逻辑块、4096 上下文、2048 批预算和关闭前缀缓存。除生命周期检查外使用异步调度。
原生 HTTP 0B 使用自动 KV 容量，仅供启动验证。离线对齐重新采集同预算的原生对照。
每个输入长度、rank、分块和张量单独用原生重复 1、2 相对 0 的最坏误差作为边界。
检查 Prelude、两次候选输出、两次 gate 输出、Coda 和两个采样位置的完整词表 logits。
要求值均有限，cos 不低于下界，rel_l2 和 max_abs 不高于上界，输入和生成的 ID 完全一致。
所有有效行的七组 int32 索引逐元素精确相等。毒化轮在保存 Core[0] 后写入 `999999`，
核对快照未受影响，在进入 Core[1] 和全部 28 个窗口读取前检查恢复结果。错误时在读取消费前停止。
仅输出各指标最坏值和错位数，保留详细数据供内网排障。同步复制、文件写入和钩子会影响计时，
这些结果仅用于正确性判断。

### 单轮能否直接生成有用的答案

**探索模式**　未取得可用的 0B 时，显式选择 `one-pass-explore` 并指定已核对的 0A 接口和权重描述指纹。
该入口不读取旧 0B，不接受 `--baseline`，只比较本次启动的两个原生引擎。接口、权重、八卡独占和
两次加载间的释放检查仍生效。不能用于证明基线可重复、RLT 对齐、动态变深或加速。

```bash
bash experiments/glm54_ascend/run_m1.sh --round one-pass-explore --exclusive \
  --expect-fingerprint "$FINGERPRINT" --gsm-sample --output-root "$HOME/glm54-m1-runs"
```

也可在宿主机通过 [one_pass_host.py](one_pass_host.py) 调用这一入口。使用私有新目录内的
`repo` 检出，工作目录与输出目录都需位于同一个读写挂载中。先在宿主机核对分配、驱动和
固件，确认当前提交后运行 `python3 -I -B experiments/glm54_ascend/one_pass_host.py --help` 查看参数。
该工具只在现有容器中执行离线实验。成功采集时，内层仍为 `INCOMPLETE`（退出码 2，含
`no_reviewed_0B`）。仅当两项 `PASS`、身份一致且资源回收通过时，宿主机才打印
`EXPLORATION=COLLECTED` 并退出 0。单看退出码 2 不能判定采集完成。失败时保留工作目录，禁止自动重试。

**已复核模式**　`one-pass` 仍需已复核的 0B。

```bash
bash experiments/glm54_ascend/run_m1.sh --round one-pass --exclusive \
  --baseline "$BASELINE" --gsm-sample --output-root "$HOME/glm54-m1-runs"
```

默认使用与基线相同的提交。若本次只改了实验工具或测试，允许显式指定
`--one-pass-base-sha <0B 的完整提交号> --expect-fingerprint <0A 摘要>`。
这要求检出包含父提交（浅克隆至少 `--depth=2`），0B 为唯一直接父提交，改动全部落在
`m1.PROBE_FILES` 列出的路径内，且通过原有校验和新版 0B 的实时八卡回执检查。
报告保留基线和实验各自的 SHA。此参数仅限 `one-pass`，不改变 `stages` 或 `lifecycle` 的校验。

**分词器预检**　每个引擎加载权重前，用本地 vLLM 分词器渲染并编码整组输入。
子任务文件 `two_pass.json` 或 `one_pass.json` 中 `phase=tokenizer` 表示正在检查，
`phase=load` 表示已取得 `tokenizer` 摘要。两侧在加载前比较 `inputs_sha256`、
模板实际开启思考的题数、评分协议和预算。引擎初始化后再用自身分词器核对一次。
不改词表、模板或权重，也不把特殊 token 的编号写死。

**评分边界**　原有 `thinking_final_v1` 要求独立的 `</think>` 特殊 token。
仅 `one-pass-explore` 额外接受以下两种表示。两者都要求编码和解码 `</think>`
能无损往返，且排除 BOS、EOS、PAD、UNK 别名。

- `added`（`glm_added_final_v1`）要求独立的非特殊 added token。检查 `added_tokens_decoder`
  中的内容和标志、双向映射与单 token 编码。短题和数学题都从最后一个真实的结束 ID
  后取答案。其他 ID 即使能拼出相同文本也不能充当这个标记。
- `split`（`glm_text_final_v1`）仅用于分词器将结束标记编码为多个 token 的情况，
  保留特殊符号解码，取最后一个完整结束标记后的文本。

两种协议都沿用 `\boxed{…}` 或末尾 `#### 数值` 规则，未闭合的推理不能计为答案。
探索模式的短题与以上两种协议的数学题请求 `reasoning_effort=low`。
若数学题的结束标记无法核验或数学题模板不兼容，六道核心题继续，报告 `gsm8k=NOT_RUN`
及 `gsm8k_reason`。不对缺失的题目赋零分。数据集变更、实际引擎错误和执行路径错误仍会中止。

**执行证据**　两个独立进程各自用相同配置预热，串行贪心生成。每个进程的 prefill 和 decode
都用同一深度。单轮只临时保留第一道门控，沿用原生 forward，在 Coda 入口核对门控输出张量
的身份，并按已注册的 MoE 顺序移动调度位置。每次检查八个 rank 的执行顺序、调用计数、原生
LM head 身份、logits 词表宽度、门控恢复和 RoPE 清理。先强制生成两个 token 验证两步路径，
此请求不计分。双轮引擎退出后若八卡健康、无进程且 HBM 仍高，最多等待 120 秒回落。
保留原有空闲判定和第二次启动前的独立检查。

**运行中查看进度**　宿主机入口先打印 `WORK` 路径。在另一个终端设置 `WORK` 为这个路径后，
以下命令只读最近的心跳与进度。可重复查看，不必重启引擎。

```bash
tail -n 4 "$WORK/local.log"
for file in "$WORK"/runs/m1-*/*-progress.jsonl; do
  if [[ -f "$file" ]]; then tail -v -n 4 "$file"; fi
done
```

- 控制器每 30 秒向 `local.log` 写入 `HEARTBEAT`。`elapsed_s` 从该子进程启动算起，
  `checkpoint_age_s` 是最近一次状态文件更新距今的秒数。心跳只表示控制器仍在等待。
  每侧 3600 秒预算含加载，心跳不会重置预算。超时前的读数保存在 `jobs.*.timeout_snapshot`。
- `two_pass.json` 和 `one_pass.json` 用原子替换更新。先检查 `phase`，再读 `progress`。
  `execute` 阶段的 `*-progress.jsonl` 每行一条事件，含 UTC、执行阶段累计秒数与当前步骤秒数。
  `engine_tokenizer` 核对引擎分词器，`depth_begin` 等待八卡安装探针，`prepare_cases` 准备题目，
  `smoke` 验证两步生成。此后每题 `short` 生成并评分，紧接着 `replay` 逐前缀重算。
  六题后执行 `gsm8k`，最后 `depth_end` 回收并核验八卡证据。`phase=shutdown` 表示正在关闭引擎。
- `engine_observer=true` 时，只查看当前进程中 V1 客户端返回的 CPU 端 token 列表。
  `engine_steps` 计返回次数，允许空批次。`engine_tokens` 计该步骤已观察到的 token 数。
  在第一次返回、首个 token、之后每新增 16 个 token 或间隔 10 秒后有返回时更新。
  `replay` 每完成一个前缀记录 `completed/positions`。若观察器不可用，仍有请求级事件。
  `generated` 表示自由生成已返回且通过检查，`scored` 表示已处理答案。
- `*-tokens.jsonl` 逐行追加未核验的引擎输出，供内网核对尚未返回的请求。`*-quality.json`
  在每题生成返回、评分、整题回放完成后分别原子更新。前者可能有尚未完成的 token，
  后者可能缺少 `text` 或 `teacher_forced`。`quality.complete=false` 的部分数据只供定位。
  强制结束后子进程文件可能仍显示 `RUNNING`，最终状态以控制器 `summary.json` 为准。
- `*-stacks.log` 每 120 秒记录一次驱动进程 Python 线程栈。文件中 `Timeout` 是定时采样标记，
  任务超时看控制器的 `timeout_two_pass` 或 `timeout_one_pass`。对比最后两次采样与相邻心跳，
  区分等待首个 token、持续解码和逐前缀回放。调用栈、题面、答案和原始 ID 只留内网。

### 双轮原生 Eager 小样诊断

若双轮在第一题崩溃，先在宿主机用[只读脚本](depth_evidence.py)核对旧目录。指定旧运行实际
提交号。默认只读实验文件。可选 `--host-logs` 只查询退出附近已有的系统记录。

```bash
python3 -I -B experiments/glm54_ascend/depth_evidence.py "$WORK" --commit "$OLD_SHA" --host-logs
```

`tokens.lines` 是行数，`tokens.tokens` 累加非空 `token_ids` 的长度。`last.end` 是最后一条有效
记录的 `offset + count`。先查 `malformed / empty / discontinuities`，不要用行数代替生成数。
`periodic.last_scheduled_utc` 仅是按采样周期推算的时刻。`child_signal` 是离线子进程在控制器
清理前的信号，`forced_kill` 只描述进程组清理。`verified_8_ranks` 是加载后的配置检查。
只有 `execution` 才包含八卡对实际路径、调用计数及探针恢复的回执。

**单独选择 `one-pass-diagnose`**。宿主机入口使用 `--diagnose-inputs-sha256 "$INPUTS_SHA256"`，
值取自旧运行的 `jobs.two_pass.tokenizer.inputs_sha256`。仍需核对镜像、接口指纹和独占窗口。
以下为容器内等价参数，使用宿主机入口后不要再执行一次。

```bash
bash experiments/glm54_ascend/run_m1.sh --round one-pass-diagnose --exclusive \
  --expect-fingerprint "$FINGERPRINT" --expect-inputs "$INPUTS_SHA256" \
  --output-root "$HOME/glm54-m1-runs"
```

在加载前和初始化后核对原探索轮六题及八道样本的完整分词摘要。权重只加载一次。
先用两步 smoke 预热。随后固定同一道 `arithmetic_en`、相同输入 ID、贪心采样、忽略 EOS。
每次请求返回后，清理异步队列中的剩余批次和结束通知，检查无在途请求和 KV 占用回落。

| 顺序 | 请求 | 主进程 token 观测 | 八卡深度探针 | 用途 |
| --- | --- | --- | --- | --- |
| 1 | `native` 64 token | 关 | 关 | 原生 Eager 对照 |
| 2 | `logged` 64 token | 开 | 关 | 估计日志与观测开销 |
| 3 | `traced` 64 token | 开 | 双轮 | 估计工作进程探针开销 |
| 4 | `replay` 1 token | 开 | 双轮 | 使用第 3 步的真实前 63 个 token，重新预测最后一个位置 |
| 5 | `restored` 64 token | 关 | 关 | 再测原生对照，观察顺序影响 |

看 `jobs.two_pass.diagnosis.legs`。`wall_s` 含本次请求的 prefill、decode 及开启的观测，
不含请求返回后的文件快照及队列清理。`first_token_ms` 是第一次从引擎观察到 token 的延迟，
`get_output_s` 包含引擎执行和等待，`observer_ms` 为返回后观测代码的累计时间。
单次对照只供定位。不同输出前缀、预热和顺序均可能影响结果。图模式、其他输入长度的在线
吞吐不可用作探针开销分母。最后一个位置的匹配也不能代替全序列 Top-1。

该诊断保留控制器心跳，禁用周期栈采样。`PYTHONFAULTHANDLER=1` 让驱动和子进程在可捕获的
致命信号发生时向本地日志写 Python 栈。`two_pass-ascend` 供 CANN 写进程日志。主机取证
按 `wait_end_utc` 前 60 秒、后 30 秒查已有记录，旧版以整轮结束时间估算。内核日志优先
`dmesg`，其次 `journalctl -k`。设备侧只统计 `/var/log/npu/slog` 中含主机本地时刻的文本行。
每类日志最多读取最近 32 个文件各 1 MiB 尾部。`coredumpctl info` 只有在能唯一匹配本次
作业时才摘录最多五帧。无记录或权限不足时标为不可用。工具不会开启或导出 core 文件。

只有 `DIAGNOSTIC=COLLECTED ONE_PASS=NOT_RUN` 表示该诊断采集结束。内层仍为 `INCOMPLETE`，
没有 0B 验收、单轮、GSM8K 推理或正式质量结论。短请求通过也不能排除长序列故障。

### 深度比较的质量指标

**阅读 `jobs.*.quality`**　`PASS` 表示执行和采集检查通过。生成质量单独解读。

| 证据 | 口径 |
| --- | --- |
| `exact` | 四道中英文短题，直接回答时最多 16 个 token。只比较最终答案，做 NFKC 归一、忽略大小写、首尾空白和末尾句号、问号、感叹号。`wins/losses` 分别表示只有单轮答对或只有双轮答对。 |
| `short_prompts` | 另有两道开放题，直接回答时最多 64 个 token。六题中若实际渲染结果仍开启思考，对应题的总上限增至 512，检查 `limit`、`missing_close`、`finish`。内网查阅两份 `*-quality.json` 中的 `text`，核对最终答案的切题、事实和连贯性。 |
| `teacher_forced_top1` | 六题按完整生成序列的 token 数加权，包含思考部分。两个引擎都使用双轮自由生成的真实前缀重新预测，分歧后仍沿用该前缀。双轮值是重新 prefill 对原 decode 的自对照，单轮值衡量与双轮自由生成的匹配。`first_difference` 从 0 计，完全匹配为 null。 |
| `replay_top1` | 在完全相同的双轮前缀上，直接比较两侧重新 prefill 的预测。该比例不能代替投机解码接受率或吞吐数据。 |
| `gsm8k` | `--gsm-sample` 使用随附八题，或以 `GSM8K_JSONL` 指向完整的 1319 行 test 文件并改用 `--gsm-limit N`。上限为 512 token，记录 `scorer`、配对胜负、未闭合数、解析失败和截断。只比较相同协议。小样本不代表 GSM8K-256。 |

[八题样本](fixtures/gsm8k-8.jsonl)取自
[OpenAI GSM8K test.jsonl](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl)
（[MIT 许可证](fixtures/LICENSE.gsm8k)）。原文件 SHA-256 为
`3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`。
按 `benchmarks.gsm8k.select_doc_ids(1319, limit=8, seed=0, split="test")`
选取原始零基行号，仅保留行号、问题和 `####` 后的标准答案。两侧验证同一份输入文件摘要与题号，
只把问题交给模型。所有原文、token ID 和日志留在内网。

## CPU 自检

```bash
python -m pytest -q tests/plugin/test_glm_loop_ascend.py \
  tests/test_glm54_ascend_round0.py tests/test_glm54_ascend_m1.py \
  tests/test_glm54_ascend_one_pass.py tests/test_glm54_depth_diagnostic.py \
  tests/test_glm54_depth_evidence.py tests/test_glm54_one_pass_host.py
python -m mypy --explicit-package-bases experiments/glm54_ascend
```

CPU 测试用替身隔离 Ascend 依赖，覆盖原生透传、真实 RLT 调度器和状态、模拟窗口读、
异常清理、反馈和判定条件。NPU 实机验收仍需按以上轮次提供证据。

### 单次加载的直答对照

给宿主机入口 `one_pass_host.py` 传 `--direct-inputs-sha256 "$INPUTS_SHA256"`，
沿用上轮输入摘要。该参数选择 `one-pass-direct`。它先复现原始输入指纹，再为直答输入
单独记录摘要。模板若打开思考区，就在输入末尾补上已核验的 `</think>`。两侧共享
同一组输入 ID、同一原生 Eager 引擎和权重。先双轮，排空队列并恢复探针后再单轮。

每侧执行两步 smoke、4 道精确题（上限 16 token）、2 道开放题（64）和 8 道固定
GSM8K 样本（16，只答数字）。六道短题按双轮生成的每个前缀逐位置回放。精确题和数学题
若截断或重新输出思考标记则记错。该分数只代表 `direct_v1` 直答协议。开放题由内网查
`two_pass-quality.json` 和 `one_pass-quality.json` 的最终文本，反馈只传评价。

查看 `jobs.paired.depths.two_pass` 和 `one_pass` 的 `execution`、`exact`、`gsm8k`、
`teacher_forced_top1` 和单轮 `replay_top1`。运行中看 `paired-progress.jsonl` 的
`depth` 与 `stage`。两侧共用一次超时预算。宿主机 `DIRECT=COLLECTED` 表示完成采集，
内层 `INCOMPLETE` / 退出码 2 仍保留未验收 0B 的事实。

### Ascend Prefill 容量分桶（实验）

在纯文本 TP+EP、DP=1、FULL_DECODE_ONLY 下，可选
`--additional-config '{"rlt_ascend_prefill_buckets":[64,128,256]}'`。
旧的 `rlt_ascend_prefill_tokens: 128` 仍只匹配 128，两个开关互斥。未配置时关闭。
仅单条首段、长度大于 1 的纯 Prefill 可使用容量桶，按最小可用容量补齐，
不得跨越最后一个 KV 页。缓存续写、混合批、跨页和超限请求走原有路径。
MRv2 保留真实 slot、采样位置和请求长度。仅注意力看到固定的因果后缀，
后缀写入使用 PAD_SLOT_ID，七锚点只保存真实行。

使用宿主机 `one_pass_host.py --prefill-buckets`，沿用 `--aclgraph` 的其余参数。
一次加载，同引擎比较开关 Prefill 图前后，Decode 图保持开启。查看
`jobs.buckets.buckets.rows` 的实际长度、命中桶、首字耗时和两个输出 token 对照，
以及 `repeat` 中跨桶复跑的结果。每次核对八卡的逐阶段回放增量。
`PREFILL_BUCKETS=COLLECTED` 仅表示采集和回放计数通过。耗时含首次执行，
输出不符必须单独报告。两 token 检查不替代数值回归或正式性能对照。

### Ascend TP × DP 与共享 EP（实验）

GLM-5.4 纯文本双轮路径可在一台机器上使用多个 TP 副本。每个副本一个
EngineCore，独立管理本地请求和 KV。由 vLLM 建组，PP=1、无上下文并行时
EP 组覆盖 TP × DP 个 rank。运行时没有写死 TP、DP 或卡数。沿用内部负载均衡，
关闭前缀缓存、推测解码、DBO、EPLB 及细粒度 LM head TP。支持 Eager 或
FULL_DECODE_ONLY。DP>1 时 Prefill 走 Eager，请省略两个 Prefill 图参数。

每个活跃副本按 Prelude、Core[0]、Core[1]、Coda 投票，空闲副本提供零票。
没有本地工作或本地进度不符时执行同一阶段的填充前向，沿用 MRv2 的无效 KV
槽位，不提交请求状态。图捕获前在 EP 组比较计划，捕获后只使用所有 rank 都
具备的桶。每一步由 MRv2 同步图模式和宽度，单 token 的 Prefill 尾段也走 Eager。

在上述宿主机命令中单独选择一个参数，每次只创建一个离线 AsyncLLM，不监听 HTTP。

| 参数 | 八卡拓扑 | 用途 |
| --- | --- | --- |
| `--hybrid-dp4` | TP2 × DP4 × EP8 | 首选探索，实际 HBM 余量待测 |
| `--hybrid-dp2` | TP4 × DP2 × EP8 | 单独测量更低的权重复制开销 |

`jobs.dp4.hybrid` 或 `jobs.dp2.hybrid` 包含三段结果。先只向组 0 发 25 token
输入，再并发向每组发长短不同的请求，最后在末组复跑最初的输入。单请求段输出
8 token，四阶段每卡各应回放 7 次。空闲组的 28 次必须全部属于填充回放，活跃组
填充回放为 0。检查所有 DP 副本和 TP rank，不依赖只返回首组结果的前端 RPC。
`same_output` 单列跨组输出哈希是否一致，`peak_allocated_mib` 是 PyTorch 分配器
峰值，设备总占用另看 npu-smi。原始逐卡数据留在本次运行目录。

`HYBRID_DP4=COLLECTED` 或 `HYBRID_DP2=COLLECTED` 仅证明以上拓扑、请求执行和回放
证据完整。原生重复基线、数值对齐、目标并发下的 KV 容量、吞吐与尾延迟需另测。

## W 系列的 KV 预算

性能测试优先选择 `one_pass_host.py --w-series tp8`，只运行 EP8 下的原生 TP8 和
RLT TP8。两组均使用完整双轮、同步调度、Eager Prefill 和 FULL_DECODE_ONLY。
用 `python3 experiments/glm54_ascend/w_plan.py` 可离线查看工作负载。

W 系列让 vLLM 在每次加载时重新测量显存，按 `gpu_memory_utilization=0.96`
规划 KV 池。所有拓扑均不指定块数或字节数，不复用缓存的启动计划。0.96 是
引擎显存预算比例，实际峰值仍需实测。M1 和图功能检查保留原来的固定池。

心跳和反馈中的 `kv_by_dp` 按 DP 编号列出每个副本的逻辑块数、双组 KV 的
估算 token 容量、满长并发估计与显存预算比例。TP 组共享逻辑块编号，不能按卡累加。
原生和 RLT 的实际容量不同或缺失时，报告保留探索性比值，标记 `kv_matched=False`，
跳过达标计数及高并发收益判定。即使容量一致，同步数据也仅用于诊断。
