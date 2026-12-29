# GLM-5.4 Ascend 按 PR 做单因素消融

[114 上的 Decode A/B/C 常驻消融](DECODE.md) 使用一份权重，比较默认六桶、增加 12 和 24、自动校准六桶。

入口是 `experiments/glm54_w/ablate.sh`。指定 `p0` 就会依次跑 `fcfs`、`short`、`long`，三次加载完成七个配置。每组使用各自的产品提交，每组结束都释放八卡。各项收益不能相加推算组合收益。

| 组 | 单项 | 比较内容 | 测点与主要证据 |
| --- | --- | --- | --- |
| pr1 调度 | fcfs | #315 上只切换 #308 的 GLM `prefer_running_core` 策略 | W3-C16-N32、W4-C32-N64，TTFT、排队和首次调度后耗时 |
| pr1 调度 | chunk | 固定 2048 上限与按 decode 占用调节准入预算 | Mixed-C16-N32、W3-C16、W4，实际分块长度、TTFT、TPOT |
| pr2 Prefill | short | 关图与 64/128/256 容量桶 | W1-C1-N8、W2-C32-N64，四阶段回放数、首字延迟、越界回退 |
| pr2 Prefill | long | 关图、只开 2048 首块、再开偏移 2048 长度 2048 的续块 | W3-C1-N8、W3-C16、W4，分别计算两个增量 |
| pr3 阶段复用 | prepared | #315 与引入 PreparedBatch 提升逻辑的版本 | W1、W2，提升次数、构建次数、TPOT |
| pr3 阶段复用 | anchors | 先做七锚点毒化，再在已有 PreparedBatch 的基础上切换快照复用 | W1、W2，七锚点快照计数、吞吐 |
| pr3 阶段复用 | hidden | 四阶段图输入复制与相邻阶段链接 | W1、W2，是否链接、实际复制次数、吞吐 |
| pr4 高并发 | buckets | 默认 6 个 Decode 桶与同数量校准桶 | W2、W7-C32-N64，真实行数和填充率 |
| pr4 高并发 | moe | 关闭与开启昇腾原生共享专家多流 | W2、W5-C8-N32，物理专家开关确认、吞吐 |
| pr4 高并发 | cdb | 单卡无权重张量对照，行数组合 1+1、3+5、16+16 | 对比双 Core 结果、7 个锚点、MLP 调用数 56→28 |

## v5 验证容量分桶与补齐

[运行说明与回传字段](V5.md)。一次加载，用六个配置分开衡量单请求图、纯多请求图、混合图、新增短桶和纯 Prefill 行补齐。

## v4 诊断 Prefill 图覆盖率

在空闲节点执行 `bash experiments/glm54_w/ablate.sh v4 "$TARGET_HOST" "$TARGET_IPV4" 1`。
使用 Phase 3 的同一产品、TP8 + EP8、异步 FCFS、0.96 自动 KV 和 15 种 Prefill 布局。
只加载一次。先让 4 条流各生成至少 4 个 token，再加入 1 条新请求。
随后跑 W2-C32-N64、W5-C8-N32、W6-C8-N64 和 W7-C32-N64。每项预热后采集一波。
全程不开 profiler。插桩会引入少量 CPU 开销，这些计时只用于诊断。

各 rank 在 Worker 完成阶段执行后记录真实 Query 长度与所选图。没有选图时，
用该批次的共享 spans 和生效的布局重算首个不满足的条件。预热数据通过快照差分扣除。
只在波次之间通过 RPC 读计数，核对八卡一致性、Prelude 输入总量和逐阶段实际回放数。
缺项标记 `REVIEW`，保留已有测量并继续后续测点。检查 `ROUTES=COLLECTED`、
`V4_DONE ENGINE_LOADS=1`、`RELEASE=PASS` 和 `LAUNCHER_EXIT=0`。

回传 `WORK/routes/feedback.json`。各阶段向量依次为 Prelude、Core0、Core1、Coda。
`coverage` 按含 Prefill 的执行组、新请求和真实 Prefill token 分别统计
`[命中量, 总量, 百分比]`。混合组里的 Decode token 和补齐量不计入 Prefill token。
`row_padding_upper_bound` 只检查给现有 `row_split` 批次增加 Prefill 行时，是否有
Decode 行数相同、总容量和单行上限足够的桶。它没有运行补行，不能用于预测加速。
各批次的 Query 长度直方图留在内网 `WORK/routes/summary.json`。
可在宿主机运行 `python3 -IB experiments/glm54_w/ablate.py report v4 --work "$WORK" --output-dir "$WORK/rebuilt"`
离线重建小报告。

## v3 GLM 昇腾 Prefill 图与原生 FCFS

在空闲节点执行 `bash experiments/glm54_w/ablate.sh v3 "$TARGET_HOST" "$TARGET_IPV4" 1`。
只跑两组定向对照。两组使用同一份产品代码，均走原有 `LoopAsyncScheduler`，GLM
在昇腾 FCFS 下设置 `prefer_running_core=True`。没有额外的预算限制或 RPC 合并。
每组只加载一次权重，启动时捕获组内所需图的并集。切换时先排空请求，再在八个
rank 同步调整可选图。每个测点预热后计时 1 波。两组均按 0.96 自动分配 KV，保持 TP8、EP8、DP1 和 Decode 图不变。
单波供筛选使用，保留边界和独立重复输出检查。

`session.hbm` 记录各卡捕图前后可用显存、引擎报告的整组图占用和分配器峰值，单位为 MiB。
`sampled_board_min` 来自约每 2 秒一次的整卡采样，`sampled_device_min` 来自运行时快照。
两个接口的容量口径不同，采样可能漏掉瞬时峰值。检查 `verified_ranks=8` 和实际 KV 容量。
`OOM` 表示记录到内存耗尽，`ALLOC_RETRY` 表示发生分配重试，缺少证据时标记 `REVIEW`。
`NO_OOM_OBSERVED` 仅覆盖本次加载的图集。切换回放不会释放图池，不能据此推算每张图的增量或两组合并后的余量。

| 组 | 对照 | 如何判断 |
| --- | --- | --- |
| `prompt` | `control → active` | 关 Prefill 图对比开启单请求和 2、4、8 请求图。测 W1、512、1024、等长和不等长输入、W2。单请求 1024 单列观察，不能用 8×128 的结果替代。 |
| `prompt` | `active → wide` | 只增加 `[2048,16,0,128]` 图。先测同时入队的 16 条短请求，再测连续补充的 W2。前者检查目标形状，后者检查它在真实批次中是否常用。 |
| `overlap` | `control → active` | 两边保持相同的纯 Prefill 图，单独打开混合图。1、2、3、4、8 条已有流各出至少 4 个 token 后加入新请求。另测 127 补齐、256 和两条同时释放的新请求。实际合批由调度器决定。 |

收尾检查 `V3_DONE ENGINE_LOADS=2`、两次 `RELEASE=PASS` 和 `LAUNCHER_EXIT=0`。
只回传 `prompt/feedback.json` 和 `overlap/feedback.json`。原始序列、分数、逐卡数据和
`summary.json` 留在实验节点。离线补报只需宿主机 Python 标准库，不启动容器或加载模型。
以下命令把报告写到新目录，打印原始摘要的 SHA-256，保留原有文件。

```bash
OUT=$(mktemp -d)
python3 -I -B experiments/glm54_w/ablate.py report v3 --work "$WORK" --output-dir "$OUT"
```

单项探针异常会标记该项的 `repeats.status=REVIEW`，独立保留计时指标。
若某组仍无法配对，离线命令会尝试另一组，最后返回 2。此时 `unpaired` 只提供可读测点的中位数。
不指定 `--output-dir` 时只会更新原目录中的 `feedback.json`。

- `hits`、`target_hits` 和 `routes` 按 Prelude、Core 0、Core 1、Coda 排列。分别是各图累计次数、
  逐波命中和实际布局及分流原因。形如 `132x5d4` 表示总共 132 个 token、5 条请求、4 条 Decode。
  `small_layouts_only` 的 W2 对照刻意关闭 16 请求图，此时看 `hits`。第一阶段落单、后续阶段才合批时保留部分命中证据。
- W2 的 `groups` 按提交顺序每 8 条一组，依次给出 TTFT、排队、首次调度后耗时的 P50 各波中位数。
  `arrivals_ms` 只统计新请求，`stream_gaps` 只统计原有流。`across_arrival_ms` 是跨过首条新请求提交时刻的返回间隔。
  合并返回多个 token 时用 `event_gap_ms`，无法推断真实 ITL。
- `MATCHED` 表示计时条件可比。输出另看 `same_first`、`same_outputs` 和 `repeats`。
  除 W2 用等宽 16 请求测点补证外，每种布局在计时结束后请求 Top-5 对数概率，独立重复两次。
  普通测点各生成 2 个 token，混合测点各生成 8 个。对照组内部、候选组内部、两组同次比较分别为
  `aa`、`bb`、`ab`。每条只看第一个分叉位置（从 0 起），记录首 token 分叉数、对方首选是否在各自 Top-5
  以及两侧较小的 Top-1/2 分差。重复波动和跨臂分叉分开报告。短样本相同不代表正式数值验收。
- 单项输出差异、未命中或缺少可选分数都保留结果并继续。设备错误、跨卡开关不一致或资源未释放时停止。

在 CPU 上联测已解包的产品和脚本时，从实验仓库外执行以下命令。设置 `SESSION` 为
`ablate.py prepare v3` 生成的 `prompt/resident` 绝对路径，使用安装了项目测试依赖的环境。

```bash
PYTHONPATH="$SESSION/repo:$SESSION/tools:${PYTHONPATH:-}" \
  python -m pytest -c "$SESSION/repo/pyproject.toml" --import-mode=importlib -q \
  "$SESSION/tools/experiments/glm54_w/prefill_cpu.py"
```

## v2 多请求、混合图和流式调度

在已有条件的空闲节点运行 `bash experiments/glm54_w/ablate.sh v2 "$TARGET_HOST" "$TARGET_IPV4" 1`。
也可以把 `v2` 换成 `batch`、`mixed`、`stream` 中的任一组单独运行。组内常驻，三次加载覆盖八个配置。默认计时一波。
两份产品都基于 #315 的 `ee5875a`，公共调度器树固定。产品提交、参数和 PID 随证据保存。

| 组 | 配对方式 | 观测重点 |
| --- | --- | --- |
| batch | 两臂共享 Decode 图，按配置关闭或打开全部 Prefill 图 | 单请求 512 和 1024、4 和 8 个同时到达的 128 token 请求、不等长的四请求、W2。W2 额外捕获 16×128 |
| mixed | 两臂都保留 128 单请求图，实验臂增加 1、4、8 个 Decode 各搭配一个 128 token 新请求 | 新请求 TTFT、各阶段实际混合回放、现有流的停顿 |
| stream | 基线 → 运行中请求优先 → 叠加混合预算 → 再叠加合并 RPC | W3-C16-N32 和 W4-C32-N64。逐项对照 TTFT、ITL、吞吐、预算触发次数和 RPC 合并次数 |

- 图实验两臂均使用 0.93 自动分配 KV，调度实验沿用 0.96。组间不直接比绝对值。
- 单请求跨页检查覆盖 257、384、385、511、512、513、896、897、1023、1024、1025 和回到 511。128 token 一页时，385–512 和 897–1024 可在末页内补齐。四请求不等长用 101、102、103、182 共 488 行，最后一条补 24 行。
- 需要同时到达的请求通过 AsyncLLM 的 keep 暂停模式入队，一次恢复。该组预热使用相同批次规模，计时包含提交和恢复。混合组在所有已有流各生成至少 4 个 token 后才提交新请求。新请求的 `new_ttft_ms` 从实际提交起计。受控到达测点只用于诊断，W2、W3、W4 沿用原有连续补充方式。
- `target_stages` 列出目标形状实际回放的阶段。异步模式下新请求可能单独完成 Prelude，随后与 Decode 一起执行 Core 和 Coda。混合组要求目标形状至少命中两个 Core 和 Coda，单请求回放不计入混合收益。每个阶段的 `counts` 是八卡一致的增量，不跨卡累加。没有命中、计数不齐或输出差异都保留并继续执行。
- `intervals` 逐波记录流式返回间隔。发生多 token 合并时只报 `event_gap_ms`，否则报告 `itl_ms` 的 P50、P95、P99、最大值和超过 500/1000 ms 的次数。`same_first` 只比较首 token，`same_outputs` 比较全部 token。仅回传各组反馈，原始材料留在节点。
- 收尾看 `V2_DONE ENGINE_LOADS=3`、三组 `RELEASE=PASS` 和 `LAUNCHER_EXIT=0`。这些标记验证采集流程，收益和输出一致性要逐项看。

## 启动

在指定的空闲宿主机上，从个人仓的独立克隆目录运行。主机名和地址由操作者明确指定。实际执行需要原有的 glm54 容器、挂载、权重与 8 张空闲卡。默认语料在宿主机 `/home/extra/glm54_work/data/sharegpt-seed0.json`。可通过 `RLT_SHAREGPT_PATH` 指定同一私有文件的其他挂载路径。脚本仅从 origin 取固定 Git 提交，容器离线运行。

```bash
bash experiments/glm54_w/ablate.sh list p0
bash experiments/glm54_w/ablate.sh p0 "$TARGET_HOST" "$TARGET_IPV4" 1
```

也可以把 `p0` 换成表中任一单项或组名。常规 W 测点预热 8 个请求，默认计时 1 波，改为 `3` 可复测三波。首屏给出后台任务的 WORK、LOG、PID。请等 `exit.code` 写入后再判定结果。

### 常驻权重的比较范围

- 三个 P0 单项默认组内常驻。FCFS 在 EngineCore 恢复调度时切换策略。短图组预捕获 64、128、256，长图组预捕获 2048 首块和续块。组内只切换允许回放的集合，Decode 图与 KV 池保持不变。
- 每次切换前等待请求及异步批次排空，清理已结束请求的临时状态。核对八卡的回放范围后恢复生成。每个配置有独立请求 ID、预热、计数差值和输出目录。每组的 `resident/run/rlt_tp8/<配置>/` 保存切换证据和逐波数据。
- 反馈的 `session` 记录加载次数、耗时、采样 HBM 和资源释放。`arms.*.switch` 记录各 rank 进程、回放范围和峰值计数是否重置。`P0_DONE ENGINE_LOADS=3` 说明三个引擎均已执行，还需看各测点的配对状态和回放计数。
- 关图对照仍持有本组捕获的图，适合评估回放收益。需要比较冷启动或显存时，在波数后追加 `--isolated`，例如 `long "$TARGET_HOST" "$TARGET_IPV4" 1 --isolated`。其他实验继续独立启动。不会因某个配置失败而自动重新加载。

```bash
tail -n 20 "$WORK/console.log"
cat "$WORK/exit.code"
cat "$WORK"/*/feedback.json
```

如果需要有序停止，执行 `touch "$WORK/STOP"`，当前加载或波次结束后在检查点退出。脚本不会启动或停止已有服务。端口占用、卡非空闲、容器变化、引擎崩溃、资源未释放会阻止继续加载。输出变化、未命中优化、计数缺失或单点完成标志异常保留证据并继续采集。

## 如何读结果

- `manifest.json` 记录脚本提交、产品提交、测点和波数。测试使用导出的产品目录，每个版本的公共 `vllm_rlt/core` 与 #315 相同。fcfs 只在测试子类中设置布局字段及对应的调度器缓存值，不引入 #308 的 DP 改动。
- 模型臂沿用 Phase 3 的 TP8、EP8、DP1、Async、FULL_DECODE_ONLY 和 INT8 KV。除 v2 两组图实验外，利用率为 0.96，KV 自动分配。pr1 的 Mixed 按 128、4096、64、2048 循环给出不同输入长度，固定输出 128。短长边界检查分别覆盖 25–257 和 2047–4097，均只生成两个 token。
- `<单项>/feedback.json` 每份最多 28 KB。仅回传这些文件和退出码。详细 `summary.json`、逐波、逐卡和引擎日志保留内网。反馈缺失可在原测试仓库用 `python3 -I -B experiments/glm54_w/ablate.py report fcfs --work "$WORK"` 从已有汇总重建。
- `pairs` 按 a→b 比较。吞吐比 b/a，延迟比 a/b，大于 1 有利于 b。延迟单位为 ms。三波先逐波计算再取中位数。`groups` 按提交顺序每 8 个请求列出 TTFT、排队、首次调度后耗时的 P50。缺失的时间戳不估算。`boundaries` 各列为输入长度、回放符合预期、完成、TTFT。
- `MATCHED` 只说明工作量、运行配置和对应机制的证据满足配对条件。`same_outputs` 和 `boundary_output_matches` 独立报告输出是否一致。出现分叉时单独调查正确性，不用该标签证明数值一致。KV 容量变化、未见回放、输出长度或结束原因不同等标记 `DIAGNOSTIC`。缺少测点标记 `MISSING`。一次测量不能证明稳定收益。
- Decode 用 ShareGPT 末 64 条校准，W7 用前 64 条。若桶不变，记 `UNCHANGED_PLAN` 并跳过第二次加载。缺证据记 `NO_CALIBRATION`。MoE 开关与运行时确认不能证明实际重叠，若已有设备任务 CSV，可用 `python3 "$WORK/moe/active/repo/benchmarks/glm_moe_overlap.py" "$TASK_CSV"` 单独分析。CDB 目前只验证合成张量路径，不能推断服务吞吐。
- 仅检查取码和参数可用 `python3 -I -B experiments/glm54_w/ablate.py prepare p0 --work "$(mktemp -d)"`。此命令不接触 Docker 或 NPU。
