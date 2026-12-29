# 114 上的 Decode ACLGraph 分桶消融

在空闲的 Server-A-4 宿主机运行 `bash experiments/glm54_w/decode-114.sh`。
该入口复用现有的 `glm54` 容器、挂载和离线权重。脚本打印 WORK 和 LOG 后在后台运行。
收尾查看 `$WORK/console.log` 中的 `DECODE_DONE ENGINE_LOADS=1`、`RELEASE=PASS`、
`LAUNCHER_EXIT=0`，只回传 `$WORK/decode/feedback.json`。原始序列和每卡日志留在本机。

## 实验设计

使用 #315 的 `ee5875a`，TP8、EP8、DP1、Async、FULL_DECODE_ONLY，Prefill 保持 Eager。
三组共用一台引擎，使用 0.96 自动分配的 INT8 KV 池，每步预算 2048，最多 32 个请求。
每卡一次捕获 12 种容量的四阶段图，共 48 张。排空请求后八卡切换允许回放的容量，
不改调度器或图内存绑定。显存测量包含整个图池，不能比较各组独立冷启动的占用。

| 组 | 可回放的容量 | 目的 |
| --- | --- | --- |
| A | 1、2、4、8、16、32 | 现有六桶基线 |
| B | A 加 12、24 | 衡量增加两桶的收益 |
| C | 从 B 加 6、10、20、28 的候选池里选六桶 | 同桶数下减少补齐 |

在 A 的计时前，独立发起一次 32 请求校准，输入各 64 token，输出依次为 4 到 128，
间隔 4 token，形成逐渐收窄的批次。只用这批的实际回放宽度选 C，固定 1 和 32，
最小化四阶段合计补齐行数。结果写入 `arms.A.calibration`，同成本优先保留原桶。
这批受控输入用于验证选桶机制，生产部署应另采真实流量分布。校准证据缺失时，
C 以 A 的桶继续采集，报告标为 REVIEW，相关配对仅供诊断。

每个测点先预热，再独立计时一波，重点关注以下负载。

- W2-C32-N64 和 W5-C8-N32 观察常规连续补充请求的吞吐与延迟。
- Width-C12-N12 和 Width-C24-N24 分别同时提交 12 和 24 个请求，输入和输出均为 64 token。以实际批宽判定是否命中。
- Variable-C32-N64 使用固定 128 token 输入和交错的 32–128 token 输出长度，三组逐请求工作量一致。
- 若有经过摘要验证的本地 ShareGPT，另跑 W7-C32-N64，允许自然结束。无语料时 W7 标为 NOT_RUN，其他测点使用确定性合成输入，记录 synthetic_fixed。语料默认路径为 `/home/extra/glm54_work/data/sharegpt-seed0.json`。

## 读数

`arms.*.cases.*.decode` 按八卡一致的单卡阶段执行次数统计，排除预热、校准、含 Prefill 的执行组和单 token 续块。
`widths` 记录实际批宽，`buckets` 记录物理回放容量，`exact`、`padded` 和 `eager` 分别累计精确回放、补齐回放和纯 Decode 走 Eager 的次数。
`stage_replays` 依次是 Prelude、Core 0、Core 1、Coda。用每个阶段、每个桶的图回放计数进行独立核对。
`padding_fraction` 等于补齐行数除以回放的总容量行数，`replay_fraction` 等于精确及补齐回放次数之和除以纯 Decode 阶段执行次数。

配对比值大于 1 表示后组改善。选桶不变、缺少计数或完成工作量不同的配对记为 DIAGNOSTIC。
输出分叉单列，保留后续测点。单波只能做筛选，不能证明数值等价或稳定提速。
在宿主机离线重建报告可运行下方命令。

```bash
python3 -IB experiments/glm54_w/ablate.py report decode --work "$WORK" --output-dir "$WORK/rebuilt"
```
