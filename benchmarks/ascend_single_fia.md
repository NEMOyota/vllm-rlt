# P0-03 单请求 Paged FIA 微基准

在 910B3、910B4 原 CANN 9.0.0 / torch_npu 2.9.0.post2 环境分别运行。每台只用一张空闲卡；同一个形状的对照在同一卡和同一 stream 完成。无需 Ouro 权重。建议从仓库根目录执行。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
OUT="$PWD/results/p003-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
python -m benchmarks.ascend_single_fia self-test --out "$OUT/cpu"
python -m benchmarks.ascend_single_fia bench --out "$OUT/bench"
python -m benchmarks.ascend_single_fia profile --out "$OUT/profile"
```

## 输入与对照

| 场景 | Q 长度 | 可见 KV 长度 |
|---|---:|---:|
| W1 | 32 | 128 |
| s1、s8、s16 | 1、8、16 | 129、104、144 |
| W3 的四个 chunk | 每次 256 | 3328、3584、3840、4096 |

每个形状只有一条请求。Q 对应逻辑位置 `[KV-Q, KV)`。最后一个维度为 128，Q 和 KV 都有 16 个头。数据在 CPU 上以固定种子 797543261 生成，再转为 BF16。同形状的所有臂共用原始 Q/K/V 和 SHA-256。其中一个头含位置标记，用来检查长上下文下错误放行未来 token。KV 池顺序沿用 RLT 的 `[物理块, 24 层, 页内 token, 头, 通道]`，取第 7 层（从 0 起）。同一形状的四套物理池有相同的 token 容量，页大小分别为 16 和 128。连续与离散描述 RLT 的物理块号；折叠到 FIA 页表后相邻 RLT 块相差 24。每种布局都记录实际页号和池 stride。只有一个物理页时两个布局故意使用同一页，该组仅作对照。

每个形状、页大小和布局下运行三条路径。

- `gather_sdpa` 调用 RLT 的 `AscendAttention._plan` 生成真实后缀计划；逐层计时调用 `_flat_kv_rows` 和 `_forward`，覆盖页表寻址、K/V gather、Q 索引、SDPA 及输出回填。
- `fia_op` 在计时前准备好层页表和 KV 视图，只计时 `torch_npu.npu_fused_infer_attention_score` 的调用。使用 TND、sparse_mode=3、inner_precise=0、右对齐的压缩因果 mask。
- `fia_layer` 使用同一 FIA 参数，每次调用按 RLT 的做法创建零拷贝视图并执行 `page_bases + layer`。判断替代价值用这一行。两种 FIA 路径都直接调用底层接口，因此可以探测单请求和 128 页的支持边界。

池中已有本次 attention 的全部 K/V。计时排除造数、写池、权重推理和调度。FIA 通用 mask 的一次性创建/上传单列在 summary.json。算子结果对照逻辑 BF16 输入的独立 CPU FP32 右对齐 attention，按元素检查 `abs(error) <= 0.016 + 0.02 * abs(reference)`。16/128、连续/离散及 FIA/Gather 另做输出交叉比较。CPU 自检可以验证索引与 mask，但只有真机调用能判定 FIA 是否支持相应形状。

## 计时口径

默认每条路径预热 10 次。干净队列上测 24 轮，轮换配置先后顺序。Python 调用返回即记 host 时间，随后同步记端到端时间。另取 24 个 NPU event 样本，不污染前一组计时。可用 `--cases w1 w3-4` 缩小范围，或用 `--warmup 20 --repeats 48` 加密临界结果。

| 输出字段（微秒） | 含义 |
|---|---|
| meta_submit_us、meta_ready_us | 从驻留设备上的原始页表重建该路径准备状态的提交、同步完成时间。取 5 次中位数，实际元数据可跨层复用。 |
| submit_us、e2e_us | profiler 关闭。调用开始到 Python 返回、调用开始到 NPU 同步完成。前者可能包含内部阻塞。空调用同步的参考值在 summary.json。 |
| stream_us | 另一组采样中两枚 NPU event 之间的时间，可含多 kernel 及提交间隙。 |
| fia_kernel_us、device_union_us | profile_windows.csv 中识别到的 FIA 硬件 kernel 时长之和、该窗口全部可见硬件任务的时间并集。 |
| host_api_union_us | 已识别的 CANN 下发事件在主机时间轴的并集；逐 API 名称、次数、耗时见 profile_ops.csv。Python、CANN、设备计时可互相重叠。 |

默认单独 profile W1 和最后一个 W3 chunk，每个形状只采一份 trace。每份 trace 仅含离散布局下 16/128 页的 `fia_layer` 和 `gather_sdpa` 各一次，窗口在调用前已排空，调用后同步。W1 的 128 页实际只有一个页号。报告中的空 kernel 时间或 REVIEW_TRACE 表示缺少可识别事件，应从保留的原始设备名称核查。真实硬件耗时只报给实际采集的形状。

## 结果判读

1. 先读两台机器各自的 summary.json。核对输入哈希、每臂 max_abs / RMS / bad_elements，以及 pairs.csv 中直接比较两种分页的结果。CHECK 要检查对应 case JSON 中的 error、numeric 或 profile_error，错误与缺失记录不作为性能结论。
2. 在 bench/pairs.csv 筛选 `page=16, method=fia_layer, comparison=vs_gather_same_page`。paired_e2e_speedup 是逐轮的“对照耗时 ÷ 当前耗时”中位数。大于 1 表示当前路径更快。结合 faster_rounds、P50/P90 和两台机器的结果判断。先单独看 W1，再看 W3 各 chunk。
3. 用 `method=fia_op, comparison=page16_vs_128` 判断页大小对裸调用的影响；用 `scattered_vs_contiguous` 检查物理分页影响，跳过单页布局。将 fia_op 与 fia_layer 的原始计时和代表性 trace 对照，可判断层页表映射是否抵消了裸算子收益。单独比较元数据准备和稳态调用。
4. 16 页数值通过、且 fia_layer 稳定优于同布局的 Gather+SDPA，即有理由进入 RLT 集成验证，即使裸 FIA 在 128 页上更快。该微基准只支持算子级结论，整模型 TTFT 需集成后另测。

优先回传 bench/{summary.json,records.csv,pairs.csv} 和 profile/{summary.json,profile_windows.csv,profile_ops.csv}。每个形状的 JSON 含原始样本和实际页表，便于复核；若某组报错或有未识别的 kernel，再附对应 case JSON 与 trace。
