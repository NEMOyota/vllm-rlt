# TP-safe CUDA Graph Padding 源码审查

测试对象为 vLLM 0.35.0rc0 与 vllm-rlt 75313ccb7a9b009984a991626372c8c02fad57d2。Phase A 快照为 eb2cd19d4ea85963855a2e9c5f3aa6c120343242。功能由 additional-config 中的 rlt_tp_decode_padding 显式打开。复现附件、性能探针、公开请求长度数据与服务日志独立于产品补丁。

## 运行时发现

Phase A 启动时检查各进程捕获的宽度。在请求执行阶段，行缓存、借用输入和元数据都属于本进程。只要一个进程的这些条件失效，旧代码就有可能执行本地 eager，而另一个进程已经进入物理宽度更大的 Graph。AllReduce 的输入形状乃至后续 collective 的顺序都可能失配。源码与受控分支测试覆盖这个路径。真实 GPU 测试没有主动破坏通信组，也没有把这一风险当作已观察到的生产死锁。

多进程执行器还有一个容易忽视的细节。固定版本的 WorkerProc._execute_worker_rpc 捕获普通 Exception，并只让指定输出 rank 回送结果。在非输出 rank 单独抛 RuntimeError 不能可靠通知正在等待下一次 collective 的同伴。候选在**已要求填充回放**的本地不变量失效时通过 SystemExit 退出 worker，由 MP 的进程监视器关闭 executor。该路径会中断活跃请求，恢复服务需要重新启动。具体的端到端故障恢复时延依赖执行器和部署环境。

## 从调度到回放

| 位置 | 审查结论 |
|---|---|
| core/scheduler.py、core/output.py | Scheduler 对整个调度批次生成 full_depth_decode。请求短循环、提前退出或混合不合格任务时，保留原有调度。Worker 同时核对当前算子的 spans，例如 prefill、token_count、显式位置、草稿、合并 core。调度器不分配额外请求、KV 页或采样行。 |
| worker/input_batch.py | 先使用共享的 spans 数量和启动确认的完整宽度选桶，再绑定本地 row keys。无需扩宽或超过上界时沿用原行为。已选择扩宽时，绑定失败会触发受监视的退出。实际请求数与物理工作行数分别传递。 |
| worker/cuda_graph.py | Graph key 按执行模式、物理形状、操作变体、栈和输入布局区分。每个 rank 独立验证自己捕获时的布局和视图。连续张量允许 singleton 轴的等价步幅。借用位置或掩码须匹配本地地址、设备、shape、stride 和 dtype。不同 GPU 无须具有相同地址。 |
| PreparedGraphCache、metadata | 缓存以本地签名复用匹配结果。即便条目命中，仍须 stage 当前 metadata。共享缓冲可能被上一轮 forward 改写。无法恢复 metadata、借用视图或查到必需条目时，禁止单个 rank 改走 eager。 |
| 静态 buffer、KV、采样 | 只有物理张量扩宽。尾部位置清零，dummy KV slot 使用无效映射，采样索引和请求状态仅覆盖真实行。Graph 输入按捕获布局 staging，借用静态视图必须通过身份校验。实测范围和例外见 CORRECTNESS.md。 |
| config.py | 保留 opt-in。TP1 沿用已有路径。上游配置中的并行与调度语义保持原状。 |

正常 decode 每步不新增 AllReduce 或 Barrier。启用前在 TP CPU 组执行一次相同形状的 all_gather_object，收集每个 rank 实际完成的 FULL decode 宽度。模型或后端不支持时贡献空元组。任一库存不同，所有进程关闭 padding。测试使用两个或四个真实 Gloo 进程，分别覆盖一致、一个进程不支持及一个库存缺宽，另以 mock 图测试非输出 rank 失效。结果见 rank2.log、rank4.log 和 rank-control.py。这些测试覆盖选择和进程控制，无法测量真实 NCCL 故障的恢复时间。

## 支持边界

| 条件 | 理由 |
|---|---|
| 所有 rank 执行相同算子序列，共享实际 FULL 宽度；固定输入和元数据可 staging；真实输出可裁切 | 回放正确性所需的不变量。 |
| 完整、无推测的单 token decode；独立各 pass 的 KV；已验证 Attention 和 Short Conv 后端 | 当前实现依赖的执行与状态语义。变更前需证明 dummy 行不会读写其他请求的状态。 |
| 单机 MP、纯 TP2/4；关闭 EP、上下文并行、PD、LoRA 等其他组合 | 限制在已审查的通信协议与退出机制；不是所有加速器的数学限制。 |
| 三次循环、24 层、hidden 2304、core 层 [6,18)、Mini VarLoop | 对这套 checkpoint、后端和布局的准入记录。通用 Graph manager 不再读取这些模型参数。模型状态对象检查实际 LoopLayout、KV 和 backend 类型，并暂留已测模型指纹。其他宽度或层数可以另行验证。 |
| H100 | 同一模型名或支持 BF16 不能证明 Hopper 后端、融合通信及 workspace 布局相同。TP1 复现和多卡验收入口见 H100-PLAN.md。 |

## 送审边界

补丁包含 Phase A 和 B 两个可逐一核对作者的提交。产品代码、相关回归和服务文档进入 Git。真实工作负载及诊断脚本随独立实验包提供。Contributor-intent gate 要求人类填写四个问题，并明确说明是否需要 PR。作者在本次对话中答复“看完 Phase B 报告再定”。因此是否提交上游 PR 仍待作者审阅报告后决定。其余尚未由作者回答的问题保留空白。上游 PR 未创建。

## 独立的 Pause 生命周期问题

双卡在三个请求已有输出时调用 /pause?mode=keep&clear_cache=true，API 进入 paused，冻结的请求仍列为 running，客户端等待确认超时；对该测试实例调用 /resume 后恢复。固定基线中的 get_num_unfinished_requests 继续计算已冻结请求，和此前独立分支 fix/scheduler-pause-lifecycle 所修改的生命周期逻辑一致。相关超时、状态和恢复操作保存在 t2pressure 下。

为隔离两件事，额外的 ForceAuditScheduler 在正常调度边界选择已提交至少五个输出 token、没有在途 span、允许重算的请求，调用产品调度器的 _preempt_request。请求随后通过正常调度重新计算并完成。记录每个受害请求的输出计数、计算游标和最终 token，并同时测试开启与关闭 padding。这个实验夹具检验抢占恢复，不证明上述 HTTP 暂停接口已经修复。产品提交保留既定基线，暂停补丁仍在其独立分支。
