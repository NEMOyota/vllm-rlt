# GLM-5.4 昇腾 P11 A / D 三波全量与 Profiling

本分支只加载一次 PR1 产品代码。历史 Native 和 #315 只读本地存档。
产品版本由 `plan.PRODUCT` 固定，`plan.CORE_TREE` 对应上游 `df36e14`。
每次从 Git 提取产品和脚本到独立目录，运行时配置留在本轮工作目录。

## 试验配置

113 执行 A，使用上游异步调度器，单步预算与分块上限为 2048。
114 执行 D，沿用 P11 的实验设置，仅在调度器初始化后将单步预算与分块上限设为 1536。
两机均保留引擎分配上限 2048 和在途窗口 8192。每机只捕获本组的图。
FCFS 复用 `prefer_running_core`。TP8、EP8、DP1，INT8 KV，利用率 0.96，
由引擎自动分配 KV。记录解析后的调度配置、块数和 token 容量。

| 每卡捕获项 | 容量或布局 | 四阶段合计 |
| --- | --- | ---: |
| Decode FULL | 1、2、4、8、16、32 请求 | 24 |
| 单请求 Prefill FULL | 64、128、256、512、1024 token | 20 |
| 多请求 Prefill FULL | 256×2、512×4、1024×8，启用安全行填充 | 12 |
| PIECEWISE | A 用 128、256、512、1024，D 加 1536 | A 16，D 20 |

多请求布局的第一个数为整个批次的 token 容量。PIECEWISE 按总 token 数选择，
支持混合批次、续块和有历史上下文的单 token 尾块。每条 PIECEWISE 记录可以包含
多个图段。未命中图时按产品逻辑回退。逐卡核对捕获清单，分阶段记录去掉预热后的
实际回放次数。没有采集所有 Eager 调用，因此不能由回放次数推算覆盖率。

## 在两台宿主机各排队一次

宿主机需要 Git、Python 3.9+、已有的
`glm54` 容器和空闲八卡。原始语料默认在
`/home/extra/glm54_work/data/sharegpt-seed0.json`，可用 `RLT_SHAREGPT_PATH` 指定。
原始语料和完整日志只保留在内网。

从干净检出目录运行以下只读检查。它核对语料和两份历史数据，不访问容器。

```bash
bash experiments/glm54_w/phase3.sh check
```

脚本按主机名和 IP 选组，等待之前的 Phase 3 或消融任务释放锁，再检查设备空闲情况。
不安装依赖，不启停服务。它会打印本轮 WORK、日志和 PID，在后台运行。

```bash
bash experiments/glm54_w/phase3.sh queue
```

用打印的路径设置 `WORK`，查看 `$WORK/console.log` 和 `$WORK/exit.code`。
需要计划停止时在工作目录创建 `STOP` 文件。等待当前波结束和资源回收。

## 计时和采集

- W1–W7 共 14 个测点，每点先预热 8 个请求，再跑 3 个计时波。56 条记录逐波
  写入 `run/rlt_tp8/waves.jsonl`，语料和生成文本不写入报告。
- 每个请求从首个非空输出起计算相邻事件间隔。若一个事件含多个 token，
  将该测点标为 `event_gap`，不估算逐 token 时间。P50、P95、P99 取三波中位数，
  最大间隔取三波最大值，长间隔次数求和。历史基线不补算 ITL。
- 计时后先写 `run/rlt_tp8/benchmark.json`，再用常驻引擎在 rank 0 采集
  W1、W3 各一个 ops 和一个 full 请求，关闭 profiler 后单独观察 W3-C16 排队。
  释放引擎后逐个导出。采集前检查 32 GiB 可用磁盘空间。
- 板级 HBM 约每两秒采样，分开统计跑分和 Profiling。采样可能漏掉短时峰值。
  异常计数、历史缺项或导出失败单独记录，保留已经完成的测点。

## 比较与补报

历史基线来自 113。114 没有本地基线时输出 PARTIAL 并保留所有绝对指标。即使有存档，跨机对比也只作诊断。
脚本自动在工作目录下匹配 `tp8-full.*` 和 `p3-315.*`，核对完整 waves SHA-256、
产品版本、成功臂、波次、工作量和重算指标。缺一份时仍然采集，只生成可用比较。
如需指定存档，设置 `RLT_NATIVE_WORK` 和 `RLT_315_WORK` 指向历史 WORK 根目录。
已有结果可在宿主机离线补报，无需加载模型。

```bash
bash experiments/glm54_w/phase3.sh report "$WORK"
```

吞吐比为候选除以基准，延迟比反向。五项比值均达到 0.95 才过筛。
逐请求输出长度或停止原因不同、运行配置或 KV 容量不同、图证据不全时仅作诊断。
性能筛选不能证明输出逐 token 一致或 RFC 正式达标。

回传 `run/feedback.md`、`run/three-way.md` 和 `run/profile.json`。
计时成功看 `RESULT=COLLECTED` 和 `ENGINE_LOADS=1`。分别核对
`THREE_WAY=COMPARED`、`PROFILE_RESULT=EXPORTED`、`RELEASE=PASS` 和
`POST_EXPORT_RELEASE=PASS`。若报告为 PARTIAL 或 Profiling 异常，先查存档和
已保存的计时数据，避免重复跑全量。
