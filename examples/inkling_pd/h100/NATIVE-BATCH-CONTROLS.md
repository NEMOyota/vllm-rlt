# 单 H100 原生 Inkling 批次对照

[首轮单卡实测结果和完整 logits](results/native-batch-h100/README.md)

目标是判断相同的 Request 0 在不同批次中生成的首 token 和完整 logits 是否变化。运行器使用固定版原生 vLLM，在同一张 H100 上启动一个 TP1 服务。启动后从实际 worker 校验模型类、三个 Core pass、独立缓存、BF16 和 eager。模型清单的每个文件都须通过 SHA-256 校验。

| 组 | 客户端并发 | 固定请求 | 每种探针状态下的次数 |
|---|---:|---|---:|
| A | 1 | 0 | 3，含两次穿插基线 |
| B | 4 | 0–3 | 1 |
| C | 8 | 0–7 | 1 |
| D | 4 | 与 B 相同 | 10 |
| E | 8 | 与 C 相同 | 10 |

每个提示包含 128 个 token。请求 i 的第 j 个 ID 为 `(17*j + 113*i) % 10000 + 100`。客户端直接发送 token IDs，逐个核对服务返回的提示。每个请求生成一个 token，temperature 为 0，seed 为 0。八条请求预热后，先关闭探针跑 25 波，再开启探针重复同一计划。D/E 交替改变先后顺序。每波内部用屏障同时释放客户端线程，下一波开始前等待服务空闲。每步 512-token 的调度预算意味着 C8 可以跨步执行。

## 执行

在挂载原有模型卷且有足够本地 SSD 的 Linux Pod 上，从该分支的代码目录执行：

```bash
set -eo pipefail
findmnt -T /workspace
df -h /opt
bash /workspace/scripts/h100-volume-kit/bootstrap-local.sh --release inkling-h100-v1
src=$(git rev-parse --show-toplevel)
source /opt/rlt-runtime/scripts/bootstrap.sh
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
/opt/rlt-runtime/scripts/select-rlt.sh native python -u \
  "$src/examples/inkling_pd/h100/native_batch_controls.py" \
  --out /workspace/results/h100-native-batch --gpu 0
```

默认仅监听本机 20480 端口。每次运行创建独立的 `native-batch-*` 目录，保留启动参数、服务日志、有效模型身份、端口占用及释放记录。发生异常时保留已采集的波次，可在新目录独立复跑。

## 解读

先查看 `summary.json` 中 A/B/C 的 `off_token`。再查看各宽度所有重复的 token、探针开启后的 top-2、margin，以及相对初次 A 的 FP32 逐位比较和最大有限误差。将 `off_on_target_mismatches` 与实际物理布局一起解读；同标签的两次 HTTP 波次可能经历不同调度。若各组均选中同一 token，完整 logits 仍可能不同。不同运行结果只反映实际观察到的输入和调度。

`steps.jsonl` 按原生 forward 步记录实际请求顺序、请求槽、每段起止偏移、物理 token 数、填充后形状、输入 ID、位置和 logits 索引。`samples.jsonl` 将目标的请求行、物理 token 行和词表 logits 行关联起来。`a0.npy` 等文件为进入采样器前的完整目标词表向量，以 FP32 无损保存已观察到的数值；原 dtype 保存在采样记录中。

若客户端宽度变化但目标的实际形状未变化，`target_shape_contrast` 为 `UNOBSERVED`。重复性统计单列完整记录几何一致的波次，包括请求顺序、各行 token 区间和槽位。该探针观测模型运行器的输入和采样边界，具体 GEMM 或 attention kernel 的归因仍需要算子级观察。原生单卡结果独立于 P/D Gate 4 的判定。

## 本地回归

```bash
python -m unittest discover -s examples/inkling_pd/h100 -p test_native_batch_controls.py -v
```
