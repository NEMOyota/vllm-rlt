# Round 5 双 H100 首轮复核

对象为 2221a71。两个附件的 SHA-256 分别为 fb18c03512cb683d28f5f81f2902761d446fbd15a11e44183f55b71de182d005（checkpoint）与 d7b55f8a54c55b23e4345beb1e4f842a063e84fb199a41003634bd26e5b6f7d0（key-service-logs）。此轮无新 GPU 测量。复算命令如下，其中两个路径分别指向独立解包后的目录。

```bash
python examples/inkling_pd/h100/round5_checkpoint_review.py "$SERVICE_LOGS_DIR" "$CHECKPOINT_DIR"
```

## 首次服务故障与启动重试

首次 prefill.log 的模型后端是 Inkling2LoopForConditionalGeneration。处理第一个普通单体请求时，vllm_rlt/core/scheduler.py:201 读取 request.loop_params，收到原生 Request，抛出 AttributeError，随后 EngineCore 退出，API 返回 500。两端缓存注册在此之前已完成。重试日志显示 LoopInklingForConditionalGeneration，恢复包中可解析 rlt → vllm_rlt.plugin:register。该函数负责替换 Request 并注册模型。这解释了仅接上调度器与 worker、但进程缺少插件注册时为何能启动至 ready。缺少首次运行的打包元数据快照，无法从两份日志确定丢失了哪一个文件。

启动重试的 32-token 提示返回 251、133，单笔 25,165,824 字节 READ，96 个遥测段。UCX 日志记录 GPU-to-GPU remote memory read 的 zero-copy cuda_ipc lane，NVLink 两个方向计数都有增量。成功重试也打印了加速 IB 支持提示。

## C8 与目标位置

复算 pd-smoke/events-* 和 responses.json 得到 8 个独立 ticket、8 次 DONE，每次 37,748,736 字节。每笔 144 个有序源/宿页对，两个索引都连续的相邻边界有 48 个，遥测均为 96 段。每笔均先收到 finished_recving 再 admit，源/宿 acquire 与 retire 的块及代次相同。此结果仅覆盖正常完成的 8 个请求。

请求 1、4 的映射各有 96 个 owner，按读计划展开的源/宿描述符对与 handle 的多重集合完全一致。两份 96/96 BF16 逐位相等的对照来自 H100 上旧脚本的读回摘要。此附件没有原始 safetensors、完整 logits 或块表 NPZ。全宽 logits 数值以及 BF16 原始张量未在云端重新逐值比对。

| 请求及输出索引 | Native chunk 的 greedy | PD greedy | PD 强制发出 | PD 其他 greedy 与强制值不同的位置 |
|---|---:|---:|---:|---|
| 1，16 | 220 | 150644 | 220 | 无 |
| 4，5 | 68583 | 799 | 68583 | 19、28 |

两个目标位置之前的 token 序列与 Native chunk 相同。Native 实际行序 [1,4,5,6]、宽度 4；D 的 CODA 行序 [4,6,5,1,3,2,0,7]、宽度 8。能确认固定前缀下的候选 token 重现，尚缺相同物理几何下的 RLT 单体对照。不能据此判定 PD 特有缺陷，也不能仅凭数据搬运一致判为生成正确。

NIXL v1.5.2 的 src/core/nixl_agent.cpp:863–895 在同一个 prepared stride run 内按顺序合并源和宿两端均连续、均为密集 stride 的页对，并把合并后的 initiatorDescs 数量写入 descCount。固定版 vLLM base_worker.py 的 _build_fa_local / _block_strided_descs 对这里的同构 TP1 为每个 region 建立 strided descriptor。仅比较索引差一会漏掉 region 边界和非紧密页。本地修订保存每端实际 block stride，逐 handle 核对合并后段数、字节数及提交前全部页对。旧 map.json 缺实际 stride，本修订的严格复验需要新映射；历史状态保持原始 FAIL。

## B2 原生回放

140 个原生 worker 步（捕获及三次回放各 35 步）。rep1 和 rep3 的 35 步始终是同一个槽位置换 1 ↔ 2，槽 0 和 3 保持原号；rep2 的 35 步全部保留原槽号。三次逻辑行序相同，各请求的 HTTP 输出 token 与捕获一致。原生 states.py:99 和 133 用 free_indices.pop() 分配并用 append 归还。model_runner.py:1299 对同一通知内的完成 ID 排序。Round 5 在同一常驻服务中连续发多波，旧控制只约束队列和 token 预算。第一步的置换及之后稳定复用符合波间继承空闲栈顺序；旧记录没有原始 free list，无法指认导致置换的准确释放事件。

第 34 步三次都只剩请求 6，position 158、seq_len 159、query_len 1、prefill tokens 0，48 次实测层访问。worker.jsonl 的真实差异为 plan 0 的 scheduler_metadata 九个 int32 中的第 **2 和 6** 个索引（从零开始），不仅是摘要中列出的第一个差异。plan 0 服务 8 个 Attention owner，类型 Inkling2AttentionMetadata。固定版 attention.py:86 从通用 FlashAttention builder 继承该缓冲区；_plan_decode、_decode_attention 和 SM90 的 _fa4_attention 使用单独的分块选择、块表、seq_lens 和 query offsets，未向对应的自定义 attention 核传入该缓冲区。通用 FlashAttentionImpl 确有 scheduler_metadata 的消费者，不能对其他后端全局剔除。旧日志没有逐层 kernel/read 事件，两项数值的来源、是否为未初始化字以及历史那一调用的实际访问情况仍未取得动态证明。

修订在捕获波的首次原生分配前保存全空闲请求槽栈，重跑只在双向 live map 为空且全部槽可用时恢复同一顺序；记录边界与实际分配。逐层跟踪固定 SM90 attention 入口及 Python 对该 metadata 字段的读取，不改变字段或数值。完整原始 metadata 继续参与原判定。复跑后检查 worker.jsonl 的 attention_consumers、slot-events.jsonl、native-input-check.json 的 step_differences。缺 kernel 覆盖时不能用零次读取证明未消费。仍需排除层调用以外的读取和设备侧别名，才能决定是否单列未消费字段。三臂归因、在途取消和性能均未验收。

## 最小复测

先验证插件入口在与服务相同的 Python / PYTHONPATH 中可以通过 importlib.metadata.entry_points(group="vllm.general_plugins", name="rlt") 发现，且值为 vllm_rlt.plugin:register；检查启动的实际模型类型。复用卷上已经恢复的运行包。在装有本地修订的独立 checkout 中，令 QDIR 指向该 checkout 的 examples/inkling_pd/h100：

```bash
source /opt/rlt-runtime/scripts/bootstrap.sh
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
/opt/rlt-runtime/scripts/select-rlt.sh native python -u "$QDIR/round5_native.py" collect \
  --case chunk --gpu 0 --out /workspace/results/round5-I83-slot-control
```

单卡即可复核 B2。双卡随后单独使用 round5_pd_wave.py 的 --fixed-history 验证 handoff.json 的 submitted_descriptor_pairs=144 与 descriptor_count=96，以及原来的字节、owner、handle 和状态对照。旧运行的固定历史、运行目录和归档应保留。

Linux CPU 实验测试 54/54 通过。用原始 C8 两份 worker 事件运行现有 audit_lifecycle 也通过。新增探针和逐 handle 计数修订尚未在 H100 重跑。
