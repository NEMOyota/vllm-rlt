# TP-safe CUDA Graph Padding Phase B

候选提交为 75313ccb7a9b009984a991626372c8c02fad57d2，基于 Phase A 快照 eb2cd19d4ea85963855a2e9c5f3aa6c120343242。评测设备为 nemo-server 上的四张 RTX 3080 20 GB。TP2 和 TP4 分别表示一个实例用两张或四张卡。原生对照为同一套卡、同一 TP 度、同一 checkpoint 和 vLLM 版本。

## 当前结论

保持显式 opt-in。已定义多 rank 选择条件和本地绑定错误的 fail-stop 路径。只有通过检测的 Mini 三循环模型和已测试的后端、单机 MP 纯 TP2/TP4 才尝试扩宽。尚待在 Hopper 上验证后端/collective，并评估异常时服务重启的要求；当前压力测试时长和模型覆盖均有边界。

- TP2 公开 Azure 子集，三轮吞吐中位数。C8 的 C 对 A +168.4%、对 B -0.4%、对 D -1.9%；C16 的 C 对 A +141.1%、对 B -2.5%、对 D +2.3%；C32 的 C 对 A +75.2%、对 B -2.8%、对 D -3.4%；C64 的 C 对 A +43.0%、对 B -1.2%、对 D -3.7%。
- TP4 公开 Azure 子集，三轮吞吐中位数。C8 的 C 对 A +209.1%、对 B -0.2%、对 D -1.6%；C16 的 C 对 A +192.5%、对 B -2.8%、对 D -1.9%；C32 的 C 对 A +111.7%、对 B -2.9%、对 D -3.7%；C64 的 C 对 A +56.9%、对 B -0.6%、对 D -3.2%。

固定 history、匹配物理宽度时，2592/2592 份非空真实行张量逐值一致。选定未引用页的 canary 共比较 1440 次，观察到 0 次变化。
- TP2 同物理宽度下与原生比较的采样前 logits，12/12 份逐值相同。
- TP2 KV 压力连续 600 秒，完成 2285 条请求，峰值使用率 99.9%。
- TP4 同物理宽度下与原生比较的采样前 logits，12/12 份逐值相同。
- TP4 KV 压力连续 600 秒，完成 2811 条请求，峰值使用率 99.9%。

## 已知独立问题与送审条件

在该基线的活跃请求上，HTTP keep + clear_cache 的暂停确认曾超时。复现和维护记录见 REVIEW.md。抢占恢复验收使用有已提交输出、可安全重算的真实请求，并记录调度器实际释放和恢复的证据。默认启用还受模型/后端覆盖、服务恢复语义和测量时长限制。H100 尚待实机验证。作者已在本次对话明确答复“看完 Phase B 报告再定”。上游 PR 的必要性由作者审阅报告后决定，当前没有上游 PR。

## 抢占和性能边界

- TP2 策略 C、temperature=0，恢复后与不中断参考相同 3/3 条，首次不同的输出下标（从 0 开始）[None, None, None]。实际抢占事件 3 次。
- TP2 策略 C、temperature=0.85，恢复后与不中断参考相同 0/3 条，首次不同的输出下标（从 0 开始）[7, 14, 6]。实际抢占事件 3 次。
- TP2 策略 A、temperature=0，恢复后与不中断参考相同 3/3 条，首次不同的输出下标（从 0 开始）[None, None, None]。实际抢占事件 3 次。
- TP2 策略 A、temperature=0.85，恢复后与不中断参考相同 0/3 条，首次不同的输出下标（从 0 开始）[7, 14, 6]。实际抢占事件 3 次。
- TP2 公开轨迹 C64，显存预算对照中 C/D=96.3%，固定实际 KV 池时 C/D=95.9%。该比例依赖服务负载和容量。
- TP4 策略 C、temperature=0，恢复后与不中断参考相同 2/3 条，首次不同的输出下标（从 0 开始）[None, 12, None]。实际抢占事件 3 次。
- TP4 策略 C、temperature=0.85，恢复后与不中断参考相同 1/3 条，首次不同的输出下标（从 0 开始）[None, 14, 77]。实际抢占事件 3 次。
- TP4 策略 A、temperature=0，恢复后与不中断参考相同 2/3 条，首次不同的输出下标（从 0 开始）[None, 12, None]。实际抢占事件 3 次。
- TP4 策略 A、temperature=0.85，恢复后与不中断参考相同 1/3 条，首次不同的输出下标（从 0 开始）[None, 14, 6]。实际抢占事件 3 次。
- TP4 公开轨迹 C64，显存预算对照中 C/D=96.8%，固定实际 KV 池时 C/D=81.7%。该比例依赖服务负载和容量。
- TP4 free 受控取消，在相同输出计数后用新请求接替，受保护的存活请求 3/3 条序列相同，阶段布局相同=True。原异步混合取消波次的自由输出与无邻居参考为 2/3。
- TP4 fixed 受控取消，在相同输出计数后用新请求接替，受保护的存活请求 3/3 条序列相同，阶段布局相同=True。原异步混合取消波次的自由输出与无邻居参考为 2/3。
- TP2 固定自然历史 0-matched-resume 对 0-physical-resume，完整 prefill 布局相同=True，采样决策 288/288、选定原始 logits 39/39、选定层状态 181/181 相同。
- TP2 固定自然历史 85-matched-resume 对 85-physical-resume，完整 prefill 布局相同=True，采样决策 288/288、选定原始 logits 39/39、选定层状态 181/181 相同。
- TP4 固定自然历史 0-matched-resume 对 0-physical-resume，完整 prefill 布局相同=True，采样决策 288/288、选定原始 logits 39/39、选定层状态 181/181 相同。
- TP4 固定自然历史 85-matched-resume 对 85-physical-resume，完整 prefill 布局相同=True，采样决策 288/288、选定原始 logits 39/39、选定层状态 181/181 相同。

原始请求、启动和引擎日志、每个 rank 的图和状态探针见实验目录。有 1 条客户端检查出错记录，详见 failures-index.json。错误为空不足以证明语义比较通过，应同时核对 CORRECTNESS.md 的一致数。

独立材料包括 REVIEW.md、CORRECTNESS.md、PERFORMANCE.md、GRAPH-COST.md、GRAPH-COST-DATABASE.json、REPRODUCE.md、H100-PLAN.md、h100-kit.tar.gz、feature.bundle、series.mbox 和单提交 phase-b.patch。

## 验收清单

52/56 项通过。严格的无条件自由 token 序列相等检查保留原判定。未通过的项目如下。

- t2 强制抢占并完整重算（temperature 0.85）
- t4 同时取消与补充
- t4 强制抢占并完整重算（temperature 0）
- t4 强制抢占并完整重算（temperature 0.85）

完整 CPU 测试为 553 passed、200 skipped。最终镜像中另行执行四个相关回归模块，137 passed。独立验证包含两/四个真实 CPU Gloo 进程以及实际 GPU 轨迹。原服务 32769、32777 的恢复生成分别记录在 restored-32769.json 与 restored-32777.json。

阅读与复现包为 phase-b-review-kit.tar.gz，完整逐轮记录和原始张量为 phase-b-results.tar.gz。RAW-MANIFEST.tsv 给出原始文件校验值。
