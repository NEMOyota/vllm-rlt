# Round 5 · 分阶段实验与验收设计

本轮比较同一逻辑请求、同一前缀、同一实测物理计算步。Phase A 历史数据核对、B0 和 B1 的离线测试已运行。B2 已有原生、RLT 单体及 P/D 诊断入口，已做 CPU 回归。独立真机自回放仍待运行。

## A · 冻结历史与新运行身份

先审阅 [Phase A 证据](ROUND5-REPRODUCTION.md)。在仓库根目录可重建清单并运行设计回归：

```bash
H=examples/inkling_pd/h100
python "$H/round5_history.py" "$ROUND4_GATE4_ARCHIVE" "$ROUND3_FIXED_C8_DIR" /tmp/round5-history.json
python -m unittest discover -s "$H" -p test_round5_design.py -v
```

两个输入分别为 Windows 上的 `h100-gate4-6TRUn9.tgz` 和 Round 3 的 `history/history-1796703782482518095/natural-c8/`。为新实验分配新的 run/wave/request ID，从 HTTP、调度器到 worker 保留同一逻辑编号；同时保留物理 ID。每个 attempt 在网络卷独立写入方法版本、模型与环境锁、GPU UUID、启动参数、探针状态、请求及几何 manifest 摘要、端口占用与退出状态。恢复的模型和框架放本地 SSD，结论只引用已封存的 attempt。

## B · Capture / Replay 单独验收

**录制。** 在调度器记录到达、准入、排队、完成、释放和复用。在 worker 的实际输入准备后、各计算阶段开始时和采样前记录执行。原生模型一个 forward 内可能完成多个 pass；在原生层访问和 RLT 操作边界对应地记录 PRELUDE、CORE 0/1/2、CODA，按实际层、pass、逻辑 token 建立对应，不按两个框架的 Python 调用序号硬配。缺少一个阶段则该范围不能验收。

**逐步记录的字段。**

| 类别 | 必须能回读的数据 |
|---|---|
| 身份与顺序 | step 序号、阶段、layer、pass、整个 wave、该步有序活跃请求、请求角色、槽位代次、各请求已提交与待采样的前缀 |
| 输入与分块 | 有效与填充行数，各输入的 shape/stride/dtype、实际 token IDs、position IDs、chunk 起止、query offsets、逻辑请求到物理 token 行、采样目标到 logits 行 |
| 状态与注意力 | 每个 KV group/pass 的块表、slot mapping、有效长度与 attention metadata（prefill/decode 分段、query/seq lengths、mask、split/dispatch 参数）、Short Conv 历史及有效通道映射 |
| 输出 | 实际选择、强制 token（如有）分栏，状态及输出摘要。保留目标完整 FP32 logits、top-2 和 margin |

**回放。** 给测试服务一个独立调度适配器。按 manifest 控制每步可进入的请求、顺序、token 预算和 chunk，执行实际模型与实际缓存分配，再用独立 worker 探针记录“实际执行”。重现每一步的存活集合和缓存占有，包括曾先于目标结束的干扰请求。在各臂分别用相同前缀重建状态，禁止把参考 hidden state、预测结果或参考 KV 直接注入待测 PD 路径以制造一致性。跨进程允许物理页编号重定位；保存原始编号，按 group、pass、逻辑块、owner、代次、偏移和合法别名验证一一映射及布局。绝对地址不能作为跨设备等价依据。

**三个验收层次。**

1. **B0 · CPU 判别器。** 已用真机归档测试两个陷阱：B/C 的目标步都是 384 tokens 且完整 logits 相同，但请求顺序和采样行不同；D3/E7 的目标步一致，但整波 cohort 不同。另测错误最终采样索引必须被拒。现有 `native_batch_controls.geometry` 只验证一部分输入与采样映射。
2. **B1 · 归一化 manifest 离线测试。** `round5_geometry.py PLAN.json CAPTURE.json REPLAY.json` 校验三个输入，返回差异所属运行和字段。输入格式及最小例子见同目录 `test_round5_geometry.py`。CPU 合成用例覆盖分页重定位、槽位复用、活跃集合、行序、分块、位置、三次 Core 顺序、采样行、worker 写入位置及字段缺失。输出摘要独立比较。v1 表示有序稠密 query、私有线性分页及归一化阶段访问，按每组的块大小校验逐 token 写入。真实后端如有其他缓存寻址或稀疏行布局，须先扩展表示并加测试。B2 仍须从实际 worker 采集各项数据、核实来源，独立运行 ID 本身不能证明来源。运行 `python -m unittest discover -s examples/inkling_pd/h100 -p "test_round5*.py" -v` 可复查 B0/B1。
3. **B2 · 硬件自回放。** 先单卡 native capture→native replay，再分别做 RLT/P 和 D 的真服务自回放。至少覆盖跨 512-token 预算分块、非零采样行、Decode 期间请求退出和槽位复用。每种几何独立重建三次，比较 **计划、首次实测、重放实测** 三方；记录探针开关的自然输出。没有观察到预期的分块/复用即该用例未覆盖。完整性或几何不成立就停在 B，不开始对应的跨臂 parity 比较。

原有 `round4_matrix.py` 的单 token prefill 控制、`native_batch_probe.py` 的请求 0 采样观察及 `round4_capture.py` 的选择性张量捕获可复用。它们各自的 PASS 均不能替代 B2。若 Native 和 RLT 的调度边界无法投射到同一粒度，只报告实际匹配的子操作，整段标 `UNMATCHED_GEOMETRY`。

### B2 原生采集入口

在已按单卡手册恢复到 SSD 的环境中，从本分支仓库根目录执行。输出根目录放在 Network Volume，每次调用生成独立目录。先只跑 `chunk`。其中请求 7 的 513-token 提示用于验证真实跨步分块，其他请求采用不同生成长度以观察退出和槽位复用。这个合成提示只用于采集器自检。

```bash
source /opt/rlt-runtime/scripts/bootstrap.sh
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
H="$PWD/examples/inkling_pd/h100"
/opt/rlt-runtime/scripts/select-rlt.sh native python -u "$H/round5_native.py" collect \
  --case chunk --out /workspace/results/round5-native --gpu 0 --port 20480
```

首次采集后检查 `native-input-check.json` 中三次重跑的实际输入、非零目标行、跨步分块和槽位复用。可运行 `python "$H/round5_native.py" inspect "$ATTEMPT"` 离线重建。仅当三次重跑的 worker 输入和层顺序重复且覆盖条件满足，采集器返回 `NATIVE_INPUTS_REPEAT`。结果目录含 `waves.json`、原始 HTTP token、准入事件、scheduler 分配、worker 的实际行、各组原始块表和写入位置、目标 FP32 logits、模型身份和端口记录。探针关闭波次仍使用相同的准入控制。每个用例含一次探针关闭、一次开启采集和三次开启重跑。

原生后续用例参数为 `n0c1`、`n0c4`、`n1c4`、`n2c4` 和 `c8`。N2 的 C4 固定为 0、1、2、4。请求 1、4 分别保留位置 143、132 的完整 logits 与此前实际生成的前缀供核对。原生入口固定准入顺序，在首次采集后冻结各步 token 分配；重跑时施加对应步的总预算，独立核对每个请求的实测分配、顺序和 worker 记录。跨引擎物理页重定位、Short Conv 有效状态和 RLT P/D 对照仍待联调。这一入口成功只验证原生采集子项。

## C · 最小矩阵

对原生单体、RLT colocated（同一插件、无传输）和 RLT P/D 分别测试。中间一臂用于区分插件执行差异与 PD 特有差异。双 H100 独占，P/D 同时服务于一次传输，各对照臂顺序运行。记录 GPU 型号、权重、dtype、模型类、三次 Core、greedy、eager、vLLM/CUDA/torch、分块预算。必要时在 D 的设备上重复 colocated 控制，排除设备差异。

| 用例 | 请求、几何和观测点 | 验收问题 |
|---|---|---|
| N0 | 原生，请求 0，原 C1/C4，取首 token | 已知原生正对照，只做冒烟。 |
| N1 | 原生，请求 1，原 C4 和 C8，32-token 自由生成，再给共同前缀至输出 15 | 在输出 16 读取未强制的选择与完整 logits，能否原生复现 220/150644？ |
| N2 | 原生，请求 4，原 C8；另建固定 C4 `[0,1,2,4]`，给共同前缀至输出 4 | 在输出 5 检验 68583/799；新增 C4 只作规模对照。追踪退出与槽位复用。 |
| P0–P3 | C1 基线、C8 整波、请求 1/4 各自的新捕获候选几何 | 三臂比较 prefill 最后有效 token、各 pass 的 KV/Short Conv/辅助状态、hidden、logits。 |
| D1/D4 | 同一 prefill 状态来源、真实 NIXL READ 后，以相同输入历史、相同 decode 活跃集合和各行位置运行 | 逐项比 P 导出前、D 接收完成且首次消费前、colocated 对应位置，以及 D 第一次消费和失败点后的输出。 |
| 自然回归 | 固定八条原始输入，C1/C4/C8，不使用回放调度，分别记录探针 OFF/ON | 自由生成仍能否出现原始分歧；OFF 波次没有测到的物理条件标未知。 |

N1/N2 和跨臂候选几何每种至少三次成功匹配的独立执行，报告分母、未匹配次数、同几何 logits 的重复性与探针影响。若参考自身在相同记录几何下波动，先报告控制未稳定。先比较完整原 dtype 的有效状态、各 pass 与完整 logits 的位级结果；padding 独立报告、物理页完整性与非目标页 canary 分开验证。仅当输入/状态/几何均可比较才给 `PREFILL_PARITY_PASS` 或 `DECODE_PARITY_PASS`。Native 两种几何复现分歧只支持 `NATIVE_BATCH_SENSITIVE`；还须独立检验 PD 是否叠加了新误差。

## D · 首个张量差异

仅对 C 中实际匹配但输出不同的 pair 启动。第一轮按模型执行顺序记录输入、各阶段各 pass 边界、最终 hidden 和 LM Head 输出摘要。第二轮只在最早不一致的层记录 Q/K/V、attention、输出投影、MLP、Short Conv、残差及其输入。采样行、权重、输入、状态、精度开关及实际 dispatch 同时对账。融合路径未被观察时，标明最后相同点和最早不同点之间的区间。

保留首差张量原 dtype 与独立 FP32 副本，记录 shape、stride、首个不同索引、不同元素数、最大绝对误差、相对 L2、余弦及 BF16 位级结果；对 logits 另存全向量、top-2 与 margin。输入已不同则向上游追溯。只有相同输入上稳定复现、且 RLT 单体与 PD 的对照将差异限定在 PD 环节时，才标 `PD_SPECIFIC_FAIL` 并提出最小修复。

本地可执行 `python "$H/round5_tensor.py" plan.json reference.json observed.json`。计划按执行顺序列出 `tensor_points`，两个观测文件各含同序的 `tensors` 项，每项含 `point`、`kind`、`dtype` 和相对该观测文件的 NPY 路径 `file`。BF16 用原始 uint16 位模式，FP32 logits 使用完整向量。工具先执行三方几何校验，再报告最后一致点、首个不同观测点、首差索引与误差；未观测的融合内核区间须保留为待定位。

## E · 传输与生命周期

历史取消回读命令如下。同一请求的原生采样开始时间须晚于或等于调度器接受取消的时刻；只有同一 transfer 的采样可用于判断重叠。即使返回 `OVERLAP_OBSERVED`，仍须独立核对后继请求、页和句柄释放及停止输出，才能给整项结论。

```bash
python "$H/round5_cancel.py" "$ROUND4_GATE4_ARCHIVE" \
  --member plugin-retry.qy4BTJ/cancel_inflight/events-8767.jsonl
```

- 每个目标把 ticket、源/宿引擎、请求、注册代次、transfer ID、逻辑块与物理页串联。比对 P 发出前与 D 实际消费前的 KV 及 Short Conv，有效数据、padding、canary 分别记账。核对正字节 READ、DONE、源端租约释放和 D 消费顺序。原 13 次成功 READ 作为背景。
- 保留 `max_tokens=1`、合法后继和资源归零回归。注册身份用生产端权威代次及实际 metadata 变化核对；离线验证陈旧、未来值和重复票据拒绝。硬件采用真实空闲重注册与合法后继 READ，核对远端 agent、描述符、回调和接收状态。单凭代次数值增加无法判定失败。
- 在合法请求和已批准容量内，分档扩大真实传输；预先规定长度、每档次数与停止条件。按同一原生 transfer 的单调时间轴核对：提交 → 真实 PROC → 客户端取消 → 调度器接受 → 接受后再次观测 PROC → 终态/静默 → 回收。记录接受后无后续 token、两端页和句柄无提前释放、合法后继成功。传输先结束为 `NOT_EXERCISED`，预算内都未重叠为 `BLOCKED`；证据完整才给 `CANCEL_PASS`。不能以人为延迟 DONE、伪造状态或延迟通知替代真实 overlap。
- 完成后在本版本独立目录跑 startup 和 Gate 3 原有全部 14 项，按原运行器前置条件进入 Gate 4。每个服务退出后核对端口可绑定、占用进程、GPU 空闲及网络卷 `sync`。探针计时单独保存。Gate 5 保持暂停。

## 阶段交付与评审

本次续作从 `471c1fb` 开始。下面的命令对应新的采集器。先完成单臂自回放，再解释跨臂输出。层级追踪会同步设备和主机，不能用这些运行评估性能。

### 在已恢复的 H100 上按阶段运行

在本地 SSD 的候选 checkout 中运行。先执行 [Round 4 环境说明](ROUND4-RUNNER.md) 中的 bootstrap、CUDA 环境、已有扩展链接和 `r4` 函数定义，将 `SRC` 和 `QDIR` 改为本次候选目录。原生与插件共用已校验的模型。双卡独占，TP1 eager，P 和 D 各用一张 H100，P/D 的 NIXL 版本和拓扑由 preflight 检查。原生单卡自回放可单独先做。可从已有 `471c1fb` checkout 导入增量包：

```bash
cd "$SRC"
git fetch /workspace/archives/round5-matched-pd.bundle refs/heads/codex/h100-round5-matched-pd-correctness
git switch --detach FETCH_HEAD
export QDIR="$SRC/examples/inkling_pd/h100"
export OUT=/workspace/results/round5-$(date -u +%Y%m%dT%H%M%SZ)
export RLT_ROUND4_PORT_LOG="$OUT/port-release.jsonl"
mkdir -p "$OUT"
native() { /opt/rlt-runtime/scripts/select-rlt.sh native python -u "$@"; }
unset ROUND5_LAYER_TRACE
native "$QDIR/round5_native.py" collect --case chunk --gpu 0 --out "$OUT/chunk"
```

确认 `chunk` 的 `native-input-check.json` 为 `NATIVE_INPUTS_REPEAT`，有跨 chunk、非零采样行、槽位复用和三次实际重跑。下面用 Bash 数组接收原生执行器生成的 attempt 名称。每次重试使用新目录。先做原生 N1/N2 自由生成；固定历史另起服务。目标完整 logits、采样器选择和实际发出的 token 分开保存。

```bash
set -euo pipefail
for mode in free fixed; do
  opts=()
  if [[ $mode == fixed ]]; then opts=(--fixed-history --capture-state); fi
  for c in n1c4 n2c4 c8; do
    native "$QDIR/round5_native.py" collect --case "$c" --out "$OUT/$mode/$c" "${opts[@]}"
  done
  n1=("$OUT/$mode/n1c4"/round5-native-*)
  n2=("$OUT/$mode/n2c4"/round5-native-*)
  n8=("$OUT/$mode/c8"/round5-native-*)
  native "$QDIR/round5_native_attribution.py" "${n1[@]}" "${n8[@]}" --row 1 > "$OUT/$mode/request-1.json"
  native "$QDIR/round5_native_attribution.py" "${n2[@]}" "${n8[@]}" --row 4 > "$OUT/$mode/request-4.json"
done
```

三臂的固定历史采用原八条 128-token 请求。调度器将真实到达的请求按固定顺序送入原生或 RLT 队列。RLT 自回放只约束下一计算步的 token 预算，并记录实际 span 和 worker 输入；连接器专用步骤自行完成。每个角色复测三次，首个未匹配步写入 `self-replay.json`。P 结束且 KV 留在源端时采集，D 在真实 READ 完成后首次 PRELUDE 读状态前采集。三臂程序验证归档哈希、源票据、目标分配、注册代次、实际 descriptor 对、字节数、整宽逻辑状态和 48 次逐层访问的可选记录。

```bash
for arm in colocated pd; do
  opts=(); if [[ $arm == colocated ]]; then opts=(--colocated); fi
  r4 "$QDIR/round5_pd_wave.py" "$OUT/$arm-free" "${opts[@]}"
  r4 "$QDIR/round5_pd_wave.py" "$OUT/$arm-cap" --fixed-history "${opts[@]}"
  for i in 1 2 3; do
    r4 "$QDIR/round5_pd_wave.py" "$OUT/$arm-rep$i" --fixed-history "${opts[@]}" --replay-from "$OUT/$arm-cap"
  done
done
n8=("$OUT/fixed/c8"/round5-native-*)
for i in 1 2 3; do
  r4 "$QDIR/round5_three_arm.py" "${n8[@]}" "$OUT/colocated-rep$i" "$OUT/pd-rep$i" "$OUT/three-arm-$i.json"
done
```

`UNMATCHED_GEOMETRY` 的命令返回非零，报告保留首个不同字段。请保留该 attempt，包括返回非零前落盘的事件和张量；单独启动的 E 不依赖这一命令的退出状态。若目标位置重现差异，在新的 `OUT` 下设 `export ROUND5_LAYER_TRACE=1`，重复原生 fixed C8 及两支 fixed RLT 采集和对照，所有臂使用同一追踪设置。采集 127 及 143/132 位的真实 token 行，逐层保存进入/离开时的有效 AttnRes stack、inputs 和可用 bank。48 个访问中遗漏一个即拒绝该对照。输出 `FIRST_OBSERVED_LAYER_DIFFERENCE` 表示最早**已观测**层边界；该层内的融合算子、权重和输入状态仍须定向核实。存档较大，可用本地 SSD 临时结果目录，结束或失败后将整个目录同步到卷。

取消及重注册另起独立双卡服务。下一命令可以在固定历史对照失败后单独执行。仅在目标原生 READ 的 `PROC` 采样起点晚于调度器接受取消、目标未准入、回收与后继请求通过时给出 `CANCEL_PASS`。在健康的后继和资源回收上保留原验收条件。

```bash
unset ROUND5_LAYER_TRACE
r4 "$QDIR/round5_cancel_pressure.py" "$OUT/cancel-pressure"
r4 "$QDIR/round4_registration.py" --out "$OUT"
r4 "$QDIR/qualification.py" startup --out "$OUT/gates"
r4 "$QDIR/qualification.py" gate3 --out "$OUT/gates"
```

各实验的进程由上下文管理器退出并检查端口，关闭 Pod 前核对 `nvidia-smi` 和卷上的日志，再执行 `sync`。Gate 4 依照原有门槛独立判定。跨臂 `RECORDED_INPUTS_AGREE` 只代表已记录的字段相同；算子 dispatch、未记录的 planner 字段、页代次及跨设备重复性仍须对账。本轮没有进入 Gate 5。
