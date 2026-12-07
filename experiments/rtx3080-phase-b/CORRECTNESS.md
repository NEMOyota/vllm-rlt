# 正确性、状态隔离与运行稳定性

commit 75313ccb7a9b009984a991626372c8c02fad57d2。以下每项来自此次执行。固定完整 token history 并匹配物理宽度的逐值比较能定位状态污染；改变物理宽度时，BF16 GEMM 的归约顺序可能改变。生成字符串相同不足以断言全部内部状态相同。

## 固定 history 与物理对照

| rank | Padded 对照 | 非空张量 | 逐值相同 | 最大绝对差 | 形状不符 | 缺键 |
| --- | --- | --- | --- | --- | --- | --- |
| t2dense/r0 | Exact | 432 | 272 | 1.00000 | 0 | 0 |
| t2dense/r0 | Physical | 432 | 432 | 0.00000 | 0 | 0 |
| t2dense/r1 | Exact | 432 | 272 | 1.00000 | 0 | 0 |
| t2dense/r1 | Physical | 432 | 432 | 0.00000 | 0 | 0 |
| t4dense/r0 | Exact | 432 | 128 | 6.00000 | 0 | 0 |
| t4dense/r0 | Physical | 432 | 432 | 0.00000 | 0 | 0 |
| t4dense/r1 | Exact | 432 | 128 | 6.00000 | 0 | 0 |
| t4dense/r1 | Physical | 432 | 432 | 0.00000 | 0 | 0 |
| t4dense/r2 | Exact | 432 | 128 | 6.00000 | 0 | 0 |
| t4dense/r2 | Physical | 432 | 432 | 0.00000 | 0 | 0 |
| t4dense/r3 | Exact | 432 | 128 | 6.00000 | 0 | 0 |
| t4dense/r3 | Physical | 432 | 432 | 0.00000 | 0 | 0 |

覆盖可观测的 attention KV、short conv、stack、AttnRes bank、输入以及采样前 logits。空张量独立计数。每个数据点对应一个 rank、一个选定真实行和特定深度/位置。物理对照在相同 batch 宽度保留所有真实请求。页 canary 只覆盖所选未引用位置。

| rank | dummy geometry 数 | 异常 | 页 canary 数 | 内容变化 | 探针错误 |
| --- | --- | --- | --- | --- | --- |
| t2dense/r0 | 60 | 0 | 240 | 0 | 0 |
| t2dense/r1 | 60 | 0 | 240 | 0 | 0 |
| t4dense/r0 | 60 | 0 | 240 | 0 | 0 |
| t4dense/r1 | 60 | 0 | 240 | 0 | 0 |
| t4dense/r2 | 60 | 0 | 240 | 0 | 0 |
| t4dense/r3 | 60 | 0 | 240 | 0 | 0 |

### 采样前 logits

| TP | 两端 | 张量数 | 逐值相同 | top-1 相同 | 最大有限绝对差 |
| --- | --- | --- | --- | --- | --- |
| 2 | Exact vs Padded | 12 | 4 | 12 | 0.40962 |
| 2 | Padded vs Physical | 12 | 12 | 12 | 0.00000 |
| 2 | DPadded vs DPhysical | 12 | 12 | 12 | 0.00000 |
| 2 | Padded vs DPadded | 12 | 12 | 12 | 0.00000 |
| 2 | Physical vs DPhysical | 12 | 12 | 12 | 0.00000 |
| 4 | Exact vs Padded | 12 | 0 | 12 | 0.71646 |
| 4 | Padded vs Physical | 12 | 12 | 12 | 0.00000 |
| 4 | DPadded vs DPhysical | 12 | 12 | 12 | 0.00000 |
| 4 | Padded vs DPadded | 12 | 12 | 12 | 0.00000 |
| 4 | Physical vs DPhysical | 12 | 12 | 12 | 0.00000 |

## 随机采样、取消与补充

三种种子，live=3/5/7，物理宽度 4/8，temperature=0.85、top-k=16，每条真实行生成 12 个 token。重复结果与同物理宽度分别对照。

| 实例 | 同种子重复 | 匹配物理宽度 | 换种子后发生改变的宽度数 | 取消后重放 | 仍在运行的请求保持一致 | 新补充完成 |
| --- | --- | --- | --- | --- | --- | --- |
| t2dense | 45/45 | 45/45 | 3 | 3/3 | 3/3 | 3 |
| t2native | 45/45 | 45/45 | 3 | —/— | —/— | — |
| t2sparse | 45/45 | 45/45 | 3 | 3/3 | 3/3 | 3 |
| t2sync | 45/45 | 45/45 | 3 | 3/3 | —/— | — |
| t4dense | 45/45 | 44/45 | 3 | 3/3 | 2/3 | 3 |
| t4native | 45/45 | 45/45 | 3 | —/— | —/— | — |
| t4sparse | 45/45 | 45/45 | 3 | 3/3 | 2/3 | 3 |
| t4sync | 45/45 | 45/45 | 3 | 3/3 | —/— | — |

## 抢占、KV 压力、槽位和页复用

- t2dense 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t2forced，C，temperature=0，强制抢占日志记录 3 个事件，恢复后 3/3 条与未中断的完整 token 序列相同。
- t2forced，C，temperature=0.85，强制抢占日志记录 3 个事件，恢复后 0/3 条与未中断的完整 token 序列相同。
- t2forced，A，temperature=0，强制抢占日志记录 3 个事件，恢复后 3/3 条与未中断的完整 token 序列相同。
- t2forced，A，temperature=0.85，强制抢占日志记录 3 个事件，恢复后 0/3 条与未中断的完整 token 序列相同。
- t2pressure 在真实 sampler 调用处记录实际 slot 对应的 seed 和 logits 位置。真实行序列 6/6 在缩批与物理对照间一致，6/6 与提交的 seed+位置序列一致。异常几何记录数 0。
- t2pressure，A，temperature=0，强制抢占日志记录 0 个事件，恢复后 3/3 条与未中断的完整 token 序列相同。
- t2pressure，A，temperature=0.85，强制抢占日志记录 0 个事件，恢复后 3/3 条与未中断的完整 token 序列相同。
- t2pressure-repeat 在真实 sampler 调用处记录实际 slot 对应的 seed 和 logits 位置。真实行序列 6/6 在缩批与物理对照间一致，6/6 与提交的 seed+位置序列一致。异常几何记录数 0。
- t2pressure-repeat 连续采样 599.9 秒，2285 条请求、86771 个输出 token。KV 峰值 99.9%，中位数 88.7%，超过 90% 的采样点 276。调度器记录 0 次该负载的真实抢占。复用观测 {"requests": 2285, "observed_slots": 22, "reassigned_slots": 22, "observed_pages": 1416, "reassigned_pages": 623, "max_page_owners": 6, "static_positions_buffers": 1}。
- t2pressure-repeat 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t2sparse 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t2sync 在真实 sampler 调用处记录实际 slot 对应的 seed 和 logits 位置。真实行序列 6/6 在缩批与物理对照间一致，6/6 与提交的 seed+位置序列一致。异常几何记录数 0。
- t2sync 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t4cancel-control free，同一调度边界下比较实际断开流与自然完成，gate 中存活请求输出计数 [[5, 5, 5], [5, 5, 5]]、完整阶段布局一致=True，存活请求 3/3 序列相同，新请求相同=True。
- t4cancel-control fixed，同一调度边界下比较实际断开流与自然完成，gate 中存活请求输出计数 [[5, 5, 5], [5, 5, 5]]、完整阶段布局一致=True，存活请求 3/3 序列相同，新请求相同=True。
- t4dense 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t4forced，C，temperature=0，强制抢占日志记录 3 个事件，恢复后 2/3 条与未中断的完整 token 序列相同。
- t4forced，C，temperature=0.85，强制抢占日志记录 3 个事件，恢复后 1/3 条与未中断的完整 token 序列相同。
- t4forced，A，temperature=0，强制抢占日志记录 3 个事件，恢复后 2/3 条与未中断的完整 token 序列相同。
- t4forced，A，temperature=0.85，强制抢占日志记录 3 个事件，恢复后 1/3 条与未中断的完整 token 序列相同。
- t4pressure 在真实 sampler 调用处记录实际 slot 对应的 seed 和 logits 位置。真实行序列 12/12 在缩批与物理对照间一致，12/12 与提交的 seed+位置序列一致。异常几何记录数 0。
- t4pressure 连续采样 600.1 秒，2811 条请求、106006 个输出 token。KV 峰值 99.9%，中位数 84.6%，超过 90% 的采样点 147。调度器记录 0 次该负载的真实抢占。复用观测 {"requests": 2806, "observed_slots": 33, "reassigned_slots": 33, "observed_pages": 2060, "reassigned_pages": 608, "max_page_owners": 5, "static_positions_buffers": 1}。
- t4pressure 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t4sparse 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。
- t4sync 在真实 sampler 调用处记录实际 slot 对应的 seed 和 logits 位置。真实行序列 12/12 在缩批与物理对照间一致，12/12 与提交的 seed+位置序列一致。异常几何记录数 0。
- t4sync 跟踪到 7/7 个槽位分配给不同 owner，单槽最多 5 个 owner，dummy 尾、真实行或采样索引异常 0 次。

## 路径与各 rank 的判定

- t2cost 的 42/42 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t2cost-repeat 的 42/42 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t2dense 的 6/6 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t2native 的 5/5 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t2pressure-repeat 的 1/1 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t2sparse 的 12/12 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t2sync 的 1/1 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4cancel-control 的 4/4 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4cost 的 42/42 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4dense 的 6/6 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4native 的 5/5 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4pressure 的 1/1 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4sparse 的 12/12 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。
- t4sync 的 1/1 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 []。

短循环的原始证据为 scope2-rank*.json，完整三循环的正对照为 scope3-rank*.json。transitions-r*.json 包含受控宽度 3、17、3 在上界 16 下的逐阶段记录。启动库存分歧与运行时单 rank 绑定失败使用单独 Gloo 和 mock graph 测试。

运行错误和未通过的检查见 failures-index.json。各测试的实际对照数量、逐张量偏差和 canary 变化可在 correctness-index.json、states.json 和 native-logits.json 查阅。

## 受控抢占后的固定自然历史

从未抢占请求保存完整的 96 个输出 token，随后在记录自然 sampler 决定后逐步强制回同一历史。early 在第一个输出后退出占位请求，matched 保留第四个真实请求直到第七个输出，使第五码抢占时的重算保持四个真实请求，physical 始终保留第四个请求。plain 为关闭 padding 的三行参考。表内还核对了重算的 prefill op/深度、请求顺序及跨度。状态切片采样 rank 0 上一条真实行，完整 logits 针对三条真实行的选定位置。

| TP | 左 | 右 | 相同 seed/位置 | 自然采样相同 | top-1 相同 | 选定 logits 逐值相同 | 选定内部状态逐值相同 | prefill 布局一致 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0-early-uninterrupted | 0-early-resume | 288/288 | 288/288 | 288/288 | 9/39 | 41/181 | False |
| 2 | 0-matched-uninterrupted | 0-matched-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 2 | 0-physical-uninterrupted | 0-physical-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 2 | 0-plain-uninterrupted | 0-plain-resume | 288/288 | 288/288 | 288/288 | 9/39 | 41/181 | False |
| 2 | 0-early-resume | 0-physical-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 2 | 0-matched-resume | 0-physical-resume | 288/288 | 288/288 | 288/288 | 39/39 | 181/181 | True |
| 2 | 0-plain-resume | 0-physical-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 2 | 0-early-uninterrupted | 0-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 2 | 0-matched-uninterrupted | 0-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 2 | 0-plain-uninterrupted | 0-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 2 | 85-early-uninterrupted | 85-early-resume | 288/288 | 287/288 | 286/288 | 9/39 | 41/181 | False |
| 2 | 85-matched-uninterrupted | 85-matched-resume | 288/288 | 282/288 | 283/288 | 9/39 | 41/181 | False |
| 2 | 85-physical-uninterrupted | 85-physical-resume | 288/288 | 282/288 | 283/288 | 9/39 | 41/181 | False |
| 2 | 85-plain-uninterrupted | 85-plain-resume | 288/288 | 287/288 | 286/288 | 9/39 | 41/181 | False |
| 2 | 85-early-resume | 85-physical-resume | 288/288 | 283/288 | 285/288 | 9/39 | 41/181 | False |
| 2 | 85-matched-resume | 85-physical-resume | 288/288 | 288/288 | 288/288 | 39/39 | 181/181 | True |
| 2 | 85-plain-resume | 85-physical-resume | 288/288 | 283/288 | 285/288 | 9/39 | 41/181 | False |
| 2 | 85-early-uninterrupted | 85-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 2 | 85-matched-uninterrupted | 85-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 2 | 85-plain-uninterrupted | 85-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 4 | 0-early-uninterrupted | 0-early-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 4 | 0-matched-uninterrupted | 0-matched-resume | 288/288 | 286/288 | 286/288 | 9/39 | 41/181 | False |
| 4 | 0-physical-uninterrupted | 0-physical-resume | 288/288 | 286/288 | 286/288 | 9/39 | 41/181 | False |
| 4 | 0-plain-uninterrupted | 0-plain-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 4 | 0-early-resume | 0-physical-resume | 288/288 | 287/288 | 287/288 | 9/39 | 41/181 | False |
| 4 | 0-matched-resume | 0-physical-resume | 288/288 | 288/288 | 288/288 | 39/39 | 181/181 | True |
| 4 | 0-plain-resume | 0-physical-resume | 288/288 | 287/288 | 287/288 | 3/39 | 0/181 | False |
| 4 | 0-early-uninterrupted | 0-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 4 | 0-matched-uninterrupted | 0-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 4 | 0-plain-uninterrupted | 0-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 3/39 | 0/210 | True |
| 4 | 85-early-uninterrupted | 85-early-resume | 288/288 | 283/288 | 279/288 | 9/39 | 41/181 | False |
| 4 | 85-matched-uninterrupted | 85-matched-resume | 288/288 | 287/288 | 284/288 | 9/39 | 41/181 | False |
| 4 | 85-physical-uninterrupted | 85-physical-resume | 288/288 | 287/288 | 284/288 | 9/39 | 41/181 | False |
| 4 | 85-plain-uninterrupted | 85-plain-resume | 288/288 | 283/288 | 282/288 | 9/39 | 41/181 | False |
| 4 | 85-early-resume | 85-physical-resume | 288/288 | 282/288 | 281/288 | 9/39 | 41/181 | False |
| 4 | 85-matched-resume | 85-physical-resume | 288/288 | 288/288 | 288/288 | 39/39 | 181/181 | True |
| 4 | 85-plain-resume | 85-physical-resume | 288/288 | 282/288 | 281/288 | 3/39 | 0/181 | False |
| 4 | 85-early-uninterrupted | 85-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 4 | 85-matched-uninterrupted | 85-physical-uninterrupted | 288/288 | 288/288 | 288/288 | 39/39 | 210/210 | True |
| 4 | 85-plain-uninterrupted | 85-physical-uninterrupted | 288/288 | 288/288 | 283/288 | 3/39 | 0/210 | True |
