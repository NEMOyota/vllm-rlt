# GLM-5.4 昇腾 TP8 单臂全量与 profiling

只启动优化后的 TP8 + EP8、DP1 引擎。按 `ablation_plan.PREFILL_PIN` 取产品源码，
从独立目录运行。公共调度器沿用产品版本。Native 和 #315 只读历史文件。

从本分支的干净 checkout 运行。宿主机需要 Git、Python 3.9+、已有的专用
`glm54` 容器和空闲的八卡。保持 8078、18123 空闲。脚本不会清场或安装依赖。
将原始语料保留在工作树外，默认路径为
`/home/extra/glm54_work/data/sharegpt-seed0.json`，可用 `RLT_SHAREGPT_PATH` 指定。

```bash
bash experiments/glm54_w/phase3.sh run "$EXPECTED_HOST" "$EXPECTED_IPV4"
```

命令打印新的 `WORK`、日志和 PID，随后在后台运行。只启动一次。
`tail -f "$WORK/console.log"` 观察进度，结束后查看 `$WORK/exit.code`。
如需计划停止，在本轮 `WORK` 下创建 `STOP` 文件，等待下一阶段边界与资源回收。

## 计时与图配置

- 使用异步调度、原有 FCFS 和 `prefer_running_core`。INT8 KV，利用率 0.96，
  不固定块数及字节数。记录各臂实际容量。
- 取 V3 prompt.active 的 5 个单请求桶和 3 个多请求布局，追加 overlap.active 的
  7 个混合布局。512×4 保留单请求上限 256。排除 2048×16。每卡预期 60 张
  Prefill 图、24 张 Decode 图。独立分组的余量不能保证合并后也足够。
- 14 个 W 测点各 8 个预热请求和 3 个计时波，逐波写入
  `run/rlt_tp8/waves.jsonl`。先写 `benchmark.json` 再在原引擎上启动 profiler。
  只读计时波之间的计数器，不在前向内插桩。
- Rank 0 对 W1、W3 各采一个 ops 和一个 full 请求。随后关闭 profiler，
  单独观察 W3-C16 排队和续入请求。释放引擎后逐份导出。预留 32 GiB 磁盘空间。
  板级显存约每 2 秒采样，计时与 profiling 分开统计，短时峰值可能漏采。

## 比较与补报

运行前自动核验历史数据。可单独执行 `bash experiments/glm54_w/phase3.sh check`。
脚本在工作目录下匹配 `tp8-full.*` 和 `p3-315.*`，按完整 waves SHA-256、
产品版本、成功臂、56 行波次、工作量及重算的指标核实来源。缺一份时照常采集，
只输出可用比较。可设置 `RLT_NATIVE_WORK` 和 `RLT_315_WORK` 指向历史 WORK 根目录，
再用以下命令在宿主机重新出表，无需模型或设备。

```bash
bash experiments/glm54_w/phase3.sh report "$WORK"
```

逐波计算 P50/P95，再对三波取中位数。吞吐用候选除以对照，延迟反向。
五项比值均达到 0.95 才标记过线。逐请求输出长度或停止原因不同、运行配置
或 KV 容量不同、图证据缺失时仅作诊断。结果不能证明逐 token 正确性或正式达标。

收集 `run/feedback.md`、`run/three-way.md` 和 `run/profile.json`。
原始 trace、语料及大日志留在本地。分别确认 `RESULT=COLLECTED`、
`THREE_WAY=COMPARED`、`PROFILE_RESULT=EXPORTED`、`RELEASE=PASS`、
`POST_EXPORT_RELEASE=PASS`。历史缺失看 `THREE_WAY=PARTIAL`。
若 profiling 异常，先看已保存的计时数据和进程退出码，勿自动重跑全量。
