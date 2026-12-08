# Round 5 · PD 正确性归因与就绪状态

**当前结论为 `BLOCKED_BY_MISSING_EVIDENCE`。** 下表汇总当前证据，包括从 `471c1fb` 接续的 Linux 离线回归。

| 要求 | 状态 | 证据与待测项 |
|---|---|---|
| B2 原生采集与重跑 | CPU 联调通过，待 H100 | 已联调三臂采集器、同角色自回放、页映射及完整词表判别。尚无本版硬件采集。 |
| Native C8 归因 | 部分完成 | 原生请求 0 已证明与批次有关。请求 1、4 尚无对应的纯原生长生成归因。 |
| 请求 1 | 历史表型可复现，根因未定 | RLT 自由生成与旧固定历史均在输出 16 观察到 220/150644。尚无 Native、匹配 Prefill 或匹配 Decode 的首差张量。 |
| 请求 4 | 自由生成重复，旧固定历史未复现 | 输出 5 的 68583/799 在旧回放中变为 799/799。尚无匹配计算下的首差张量。 |
| 匹配 Prefill | 待 B2/P0–P3 | 请求集合、行和分块均须实测匹配。 |
| 匹配 Decode | 待 B2/D1/D4 | 需同历史和同活跃集合，并比对首次消费状态。 |
| NIXL 状态完整性 | 部分完成 | 13 个原生 READ 各有正字节数和完成事件；仍须对目标做逐块 KV/Short Conv 的端到端比对。 |
| 注册代次 | 部分完成 | 既有代码修复及 CPU 回归；缺同一 P 引擎真实重注册后继 READ 证据。 |
| 在途取消 | BLOCKED | 重新按 decode 请求 ID 对齐五次尝试。四次在 FINISHED_ABORTED 前已经采到 DONE。剩余一次见下。 |
| 本版本 Gate 3 | 待运行 | 双卡历史 14/14 属于先前版本。 |
| Gate 4 / Draft PR | 待验收 | 原 C8 仍失败；B–E 与本版本 Gate 3 的证据未齐。 |

对上述历史 token 和哈希现象的置信度高；目前没有证据把请求 1 或 4 的差异定位到特定内核、传输或生产代码缺陷。[数据来源](ROUND5-REPRODUCTION.md) · [实验与测试设计](ROUND5-RUNNER.md)

### 历史取消时间线

原件为 `h100-gate4-6TRUn9.tgz` 中的 `plugin-retry.qy4BTJ/cancel_inflight/`。对照 `inflight-attempts.json` 和 `events-8767.jsonl`，五次请求长度为 513、513、513、2048、4096。最接近验收的一次为 ticket `7785cb9e93c74b8bac6617b79c1039d2`。同一 decode 进程的单调时钟记录如下。

| 事件 | ns |
|---|---:|
| 观察到 PROC | 1764516171032423 |
| 客户端关闭后观察到 PROC | 1764516180993887 |
| 调度器记录 FINISHED_ABORTED | 1764516189580017 |
| 观察到 DONE | 1764516207505342 |

最后一次 PROC 记录早于调度器接受取消约 8.59 ms，DONE 的观测晚约 17.93 ms。实际完成时刻只能限定在两次采样之间。五次中有零次录到接受取消后仍为 PROC。

逐笔复算结果见 [取消观测窗口](examples/inkling_pd/h100/results/round5-design/cancel-windows.json)。前 3 次每笔传输 138,412,032 字节，随后两笔分别为 247,463,936 和 314,572,800 字节。所有字节计数来自对应 transfer 的 decode telemetry。


## 此次续作的实测和归因边界

| 目标（输出索引从 0 起） | 已知事实 | Native 在该位置复现 | 匹配 Prefill / Decode | 首差张量 |
|---|---|---|---|---|
| 请求 1，索引 16 / position 143 | 旧自然 C8 的参考为 220，PD 为 150644，旧固定前缀也见此差异 | 未测，历史 Native 只有首个输出 | 两者均缺实测 | 未定位 |
| 请求 4，索引 5 / position 132 | 自然 C8 的 68583/799 在旧固定前缀未复现，旧回放为 799/799 | 未测；新增 C4 使用 [0,1,2,4] | 两者均缺实测 | 未定位 |

**A 已回读。** [原生 25 波复算](round5-evidence/historical-control.json)支持请求 0 的批次敏感性。两个目标请求的晚期分歧无法由首 token 推断。原自然生成运行缺完整物理 schedule，即使新实验出现同一对 token，也需注明其实际运行条件。

**B 已做离线验证，硬件自回放待测。** 修复原生探针读取 KV cache group 的接口错误。对每组实际块表、写槽、重定位、跨步复用、实际 planner 输出、三个 Core pass 和目标采样行进行检查。新增 P、D 和 RLT 单体探针及每角色独立录制/重跑。CPU 反例包含 live block 错绑、descriptor 错配、写槽偏移错误、错行、缺 pass 和层内原地写覆盖。

**C/D 已接入，目标硬件样本仍缺。** P 与 D 由真实票据、引擎、代次、物理块和 READ handle 关联，验证实际请求的 96 个 KV/Short Conv owner。P 只采样首 token，D 消费 P 的首 token 续跑。强制前缀时记录实际 greedy 选择和发出值。可独立保存并比较 48 次层访问的有效输入与输出，对语义通道和物理填充分开报告。层内融合算子、未记录的 planner 字段和所有臂的页代次仍须核实。未获取样本时没有 `PREFILL_PARITY_PASS`、`DECODE_PARITY_PASS` 或 `PD_SPECIFIC_FAIL` 结论。

**E 为 BLOCKED。** 两档真实并发 READ 压力测试已接入，4096-token 目标配 1 或 3 条真实后台传输。当前版本没有新的硬件取消或重注册证据。后继、页/句柄回收及资源归零需与原生时间线共同通过。[历史五笔记录](examples/inkling_pd/h100/results/round5-design/cancel-windows.json)

**离线验收。** 实验目录 51/51、旧 Round 3 设计回归 7/7、插件 tests 566 通过 / 200 跳过。插件 tests 在 Cloud 运行时仅将固定 checkout 的 `vllm/` 加入模块路径；将整个上游 checkout 加入路径会让其中的同名 `examples` 包遮挡插件 examples。RTX 3080 的单卡合成检查因四卡中无独占空闲设备跳过。双 H100 和挂载原卷的运行环境未接入。本版 Gate 3、Gate 4 均未验收，Gate 5 未启动。[实验脚本测试](round5-evidence/offline-tests.txt) · [插件测试](round5-evidence/plugin-tests.txt) · [设计回归](round5-evidence/round3-tests.txt) · [3080 检查](round5-evidence/device-state.txt)
