# GLM-5.4 四阶段状态复用消融

在一台空闲的 8 卡昇腾主机上，使用同一引擎、同一份权重和同一个 KV 池比较四组配置。入口是 `reuse`。早期的 `pr3` 入口用于跨版本实验，需要分别加载模型。

| 顺序 | 配置 | 与前组相比增加的能力 | 观察指标 |
| --- | --- | --- | --- |
| A | control | #315 基础路径，保留普通 PreparedBatch 命中 | prepared_builds、prepared_hits |
| B | inputs | 提升可复用的预读批次，省去 Core 入口的重复准备 | prepared_promotions |
| C | anchors | 七组 Top-K 按批次独立快照，批次变化时再拆分 | anchor_saved、anchor_restored、anchor_fallback |
| D | linked | 将兼容的上游隐状态输出绑定到下游图输入 | direct、direct_fraction、input_copies |

产品版本固定为 `02b026e`，基础版本为 `ee5875a`。四组都使用产品版本，A 关闭三个新增开关。公共调度器保持不变。TP8、EP8、DP1、Async、INT8 KV、0.96 自动分配，沿用基础版的 Eager Prefill 和 FULL_DECODE_ONLY。未启用 Prefill 图、其他调度策略或历史基线替换。

## 一次启动

在现有 `glm54` 容器的宿主机执行。要求模型已在容器的 `/models/GLM-5.4-Flash`，挂载为 `/home/extra:/models`。运行目录为 `/home/extra/glm54_work`。按需预先设置本机语料路径 `RLT_SHAREGPT_PATH`，默认读工作目录下的 `data/sharegpt-seed0.json`。文件存在时校验原始摘要。缺失时，仅本实验改用确定性合成输入，报告标注 `synthetic_fixed`，只能比较同机组间差异。

```bash
bash experiments/glm54_w/ablate.sh reuse HOSTNAME IPV4 1
```

把 HOSTNAME、IPV4 换成本机短主机名和地址。末位可选 1 或 3，代表每个测点的计时波数。后台进程将结果写入新建的 WORK。复跑前先核对 exit.code。只读已有 summary.json 重新生成报告可使用以下命令，输出目录应与原目录分开。

```bash
python3 -I -B experiments/glm54_w/ablate.py report reuse --work "$WORK" --output-dir "$WORK/rebuilt"
```

## 如何判断结果

每组依次跑 W1-C1-N8、W2-C32-N64、W3-C4-N8，覆盖单流、高并发、分块长输入。每点先预热 8 个请求，再开始计时。固定输出 128 token。计时外另做两次三请求、每请求 8 token 的重复对照。报告分别给出组内复测和跨组首次分叉，输出不同不终止实验。三请求实际组批由调度器决定。

每卡预先捕获两套 Decode 图，每套有四个阶段和六种容量。A 到 C 共用普通图，D 使用直连图。切换前排空请求，八卡核对开关、图表和输入绑定。监测两套图共驻的显存峰值，无法由此推算单套图独立部署的占用。C、D 在独立测试张量上覆盖写入 999999，检查七组索引、填充行、隐状态和重排恢复。探针不修改模型的 SFA 缓冲。

查看 `reuse/feedback.json`。按 A→B、B→C、C→D 和 A→D 列出吞吐与延迟比值，大于 1 为改善。仅在对应处理实际命中、工作量一致和运行时一致时解释相邻组收益。A→D 衡量整体变化。零命中、可恢复的测量缺项单列。计数为八卡一致的每卡增量，排除预热、探针和相邻配置。direct 只统计下游输入省掉的复制。客户端一次收到多个 token 时单列 event_gap_ms，不能当作逐 token ITL。

完成后核对 `REUSE_DONE ENGINE_LOADS=1`、`RELEASE=PASS`、`LAUNCHER_EXIT=0`、session.hbm 和各组 worker PID。COLLECTED 只代表采集完整。保留本机 summary.json、日志及每波计数，只回传精简反馈。
