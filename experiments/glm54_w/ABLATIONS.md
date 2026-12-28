# GLM-5.4 Ascend 按 PR 做单因素消融

入口是 `experiments/glm54_w/ablate.sh`。优先依次跑 `fcfs`、`short`、`long`，每次只启动一项。每个 PR 组也可单独指定。组内顺序执行各自的对照，结果不能相加推算组合收益。组合版本的整套 W 验收另行安排。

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

## 启动

在指定的空闲宿主机上，从个人仓的独立克隆目录运行。主机名和地址由操作者明确指定。实际执行需要原有的 glm54 容器、挂载、权重与 8 张空闲卡。默认语料在宿主机 `/home/extra/glm54_work/data/sharegpt-seed0.json`。可通过 `RLT_SHAREGPT_PATH` 指定同一私有文件的其他挂载路径。脚本仅从 origin 取固定 Git 提交，容器离线运行。

```bash
bash experiments/glm54_w/ablate.sh list
bash experiments/glm54_w/ablate.sh fcfs "$TARGET_HOST" "$TARGET_IPV4"
```

将 `fcfs` 换成表中任一单项或组名即可。末尾可加 `3` 做三波复测。默认每个测点预热 8 个请求，计时 1 波。每个模型臂独立加载一次，每个测点使用相同请求序列。两个模型臂和无权重检查均串行，切换前核实资源已释放。任务在后台执行，首屏给出 WORK、LOG、PID。前台启动成功只说明任务已提交到本机后台。

```bash
tail -n 20 "$WORK/console.log"
cat "$WORK/exit.code"
cat "$WORK"/*/feedback.json
```

如果需要有序停止，执行 `touch "$WORK/STOP"`，当前加载或波次结束后在检查点退出。脚本不会启动或停止已有服务。端口占用、卡非空闲、容器变化、引擎崩溃、资源未释放会阻止继续加载。输出变化、未命中优化、计数缺失或单点完成标志异常保留证据并继续采集。

## 如何读结果

- `manifest.json` 记录脚本提交、产品提交、测点和波数。测试使用导出的产品目录，每个版本的公共 `vllm_rlt/core` 与 #315 相同。fcfs 只在测试子类中设置布局字段及对应的调度器缓存值，不引入 #308 的 DP 改动。
- 模型臂沿用 Phase 3 的 TP8、EP8、DP1、Async、FULL_DECODE_ONLY 和 INT8 KV。利用率 0.96，KV 自动分配。Mixed 按 128、4096、64、2048 循环给出不同输入长度，固定输出 128。短长边界检查分别覆盖 25–257 和 2047–4097，均只生成两个 token。
- `<单项>/feedback.json` 每份最多 28 KB。仅回传这些文件和退出码。详细 `summary.json`、逐波、逐卡和引擎日志保留内网。反馈缺失可在原测试仓库用 `python3 -I -B experiments/glm54_w/ablate.py report fcfs --work "$WORK"` 从已有汇总重建。
- `pairs` 按 a→b 比较。吞吐比 b/a，延迟比 a/b，大于 1 有利于 b。延迟单位为 ms。三波先逐波计算再取中位数。`groups` 按提交顺序每 8 个请求列出 TTFT、排队、首次调度后耗时的 P50。缺失的时间戳不估算。`boundaries` 各列为输入长度、回放符合预期、完成、TTFT。
- `MATCHED` 只说明工作量、运行配置和对应机制的证据满足配对条件。`same_outputs` 和 `boundary_output_matches` 独立报告输出是否一致。出现分叉时单独调查正确性，不用该标签证明数值一致。KV 容量变化、未见回放、输出长度或结束原因不同等标记 `DIAGNOSTIC`。缺少测点标记 `MISSING`。一次测量不能证明稳定收益。
- Decode 用 ShareGPT 末 64 条校准，W7 用前 64 条。若桶不变，记 `UNCHANGED_PLAN` 并跳过第二次加载。缺证据记 `NO_CALIBRATION`。MoE 开关与运行时确认不能证明实际重叠，若已有设备任务 CSV，可用 `python3 "$WORK/moe/active/repo/benchmarks/glm_moe_overlap.py" "$TASK_CSV"` 单独分析。CDB 目前只验证合成张量路径，不能推断服务吞吐。
- 仅检查取码和参数可用 `python3 -I -B experiments/glm54_w/ablate.py prepare pr2 --work "$(mktemp -d)"`。此命令不接触 Docker 或 NPU。
