# 双 H100 定向验收

代码验收快照为 `8cb97bfabfad5e5beae491dc222b2bf9cae56591`。生产文件最后一次修改位于 `54949126123abd0bf77f7aa2338062550bb10318`。原始证据输入来自 Round 3，所有新输出放入 `/workspace/results/h100-pd-round4`。

## 准备本地 SSD

在安装了运行包 `inkling-h100-v1` 并挂载网络卷 `nmig1tewrz` 的双 H100 Pod 上执行。下列命令使用同一 Bash 终端。运行前先把交付的 `round4-correctness.bundle` 放到 `/workspace/archives/h100-round4/`。

```bash
set -euo pipefail
findmnt -T /workspace
df -h /opt /workspace
nvidia-smi -L
bash /workspace/scripts/h100-volume-kit/bootstrap-local.sh --release inkling-h100-v1
export SRC=/opt/rlt-round4-8cb97bf
export OUT=/workspace/results/h100-pd-round4
export QDIR="$SRC/examples/inkling_pd/h100"
B=/workspace/archives/h100-round4/round4-correctness.bundle
if [[ ! -e "$SRC" ]]; then
  git clone -b codex/h100-round4-correctness "$B" "$SRC"
  git -C "$SRC" checkout --detach 8cb97bfabfad5e5beae491dc222b2bf9cae56591
fi
test "$(git -C "$SRC" rev-parse HEAD)" = 8cb97bfabfad5e5beae491dc222b2bf9cae56591
git -C "$SRC" diff --quiet HEAD
source /opt/rlt-runtime/scripts/bootstrap.sh
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RLT_ROUND4_PORT_LOG="$OUT/port-release.jsonl"
mkdir -p "$OUT"
old=/opt/rlt-runtime/repos/rlt-pd-nixl/vllm_rlt
shopt -s nullglob
ext=("$old"/_C*.so)
if (( ${#ext[@]} == 0 )); then ext=("$VIRTUAL_ENV"/lib/python3.12/site-packages/vllm_rlt/_C*.so); fi
test "${#ext[@]}" -eq 1
link="$SRC/vllm_rlt/$(basename "${ext[0]}")"
if [[ ! -e "$link" ]]; then ln -s "${ext[0]}" "$link"; fi
test "$(readlink -f "$link")" = "$(readlink -f "${ext[0]}")"
r4() {
  /opt/rlt-runtime/scripts/select-rlt.sh pd-nixl env \
    PYTHONPATH="$SRC" RLT_SOURCE_COMMIT=54949126123abd0bf77f7aa2338062550bb10318 \
    python -u "$@"
}
r4 -c 'from pathlib import Path; import os, vllm_rlt, vllm_rlt._C; assert Path(vllm_rlt.__file__).resolve().is_relative_to(Path(os.environ["SRC"])); print(vllm_rlt.__file__, vllm_rlt._C.__file__)'
```

双服务需要共用 Linux 网络命名空间、同一有效 UID 和相同的本地 handoff root。节点须独占，两张卡双向 P2P 可用、支持 NVLink；保留原恢复包、NIXL 1.5.2 及锁定的 Python 文件。上面的 `select-rlt.sh` 在设置 profile **之后** 覆盖 Python 源码路径，防止意外运行 Round 3 旧插件。两个服务都必须重新启动并加载候选。

## 执行与判定

```bash
export PYTHONUNBUFFERED=1
q() { stdbuf -oL -eL /opt/rlt-runtime/scripts/select-rlt.sh pd-nixl env \
  PYTHONPATH="$SRC" RLT_SOURCE_COMMIT=54949126123abd0bf77f7aa2338062550bb10318 \
  python -u "$QDIR/qualification.py" "$@" --out "$OUT"; }
q startup && q gate3
r4 "$QDIR/round4_registration.py" --out "$OUT"
q gate4
```

| 项目 | 验收证据 |
|---|---|
| Startup | 相同 ticket 的 submit、DONE、正字节 READ、GPU-to-GPU UCX READ 协议行、双向 NVLink 计数增量及相同输出 token 齐全。以 `startup.json` 和 `startup-read.json` 为准。 |
| Gate 3 | `gate3.json` 的 14 个用例全部 PASS。复核 513 边界、四个分支、有效 state、独立 padding 报告、物理页、canary、logits 与自由生成。 |
| 真实重注册 | `registration-*/registration.json` 记录同一 P 引擎在空闲状态通过官方 sleep/wake 重建注册。前后真实 registration metadata 摘要变化、代次递增、D 所见代次一致；两次 READ 均关联 ticket、请求 ID、transfer ID 和 DONE；后继 token 对照及资源回收通过。API 不支持或未观察到注册变化时为 BLOCKED。这个用例覆盖 quiescent 重注册。|
| Gate 4 | 原有生命周期、max-one、在途取消全部 PASS。错误凭据应在进入原生传输前被拒，合法后继可继续。取消必须观察真实 overlap；保留原始事件及所有失败记录。|

任一前置 Gate 失败即暂停正式验收。CPU 的生产端证明测试不能替代正在传输时的重新注册、真实回调取消和 peer 回收证据。若一次硬件运行无法建立这些条件，在报告里单列 BLOCKED。

## C1/C8 定位

在 startup 与 Gate 3 均通过、服务和端口已回收后执行。若 Gate 4 已发现 C8 差异，可独立运行此诊断并保留 Gate 4 原判定。固定历史采用原始 C8 文件；C1 针对同一第 7 号提示，不以另一条短提示作对照。

```bash
SOURCE=/workspace/results/h100-pd-41594fa/gate4/lifecycle-1796703519669759034/natural-c8.json
test -s "$SOURCE"
r4 "$QDIR/round4_matrix.py" --source "$SOURCE" --out "$OUT"
sync -f "$OUT"
```

每个独立 attempt 的 `c8-diagnostic-*` 目录包含 C1/C8 双路径自然生成和固定历史、完整 FP32 词表向量、实际采样行几何、scheduler spans 以及可映射到焦点行的算子输出。`cross-width-logits.json` 比较同一提示在四臂间的六种组合。`first-logit-metrics.json` 提供最大绝对误差、相对 L2、余弦、BF16 舍入位比较、top-1/top-2 及 margin；`first-observed-activation.json` 记录捕获顺序中的第一个已观测差异。缺少映射、融合路径绕过观察点或序列不完整时，不能声明找到了首个因果算子。

`projection-controls.json` 用同一份真实的首层 QKV operands 做同形回放和单行回放；参考与 P/D 的同形控制需使用相同权重和实际 dispatch。`common.jsonl` 记录 kernel 与精度开关。该控制仅证实所测投影的行为。若全模型匹配几何仍未建立，应标记 **BLOCKED**。只有可重复定位到具体层后才开展该层的精度、split-K 或逐请求投影单变量 A/B。

同一次诊断还会单独启动一对服务。两轮各发 8 个相同顺序、相同提示、只取 1 个 token 的请求，prefill 调度器集齐后按逻辑行号放行。只有实际采样批次几何、焦点行 PRELUDE / 三个 CORE / CODA 的有序 spans 匹配，且 8 个 ticket 都有对应的原生 READ 完成记录，才能判定定向对照。匹配后逐位比较 8 个完整 logits 向量；相等为 PASS，不等为 FAIL，几何或传输证据缺失为 BLOCKED。结果在 `matched-prefill/decision.json`。这个结果只覆盖 position 127。默认焦点行是 7，另两条自然生成失败请求可分别用 `--focus-row 1`、`--focus-row 4` 复查。

端口日志在服务就绪时记录监听 PID 和程序名，在关闭后记录 TCP 状态及恢复可绑定的时刻。故障后检查 `ss -lntp`、`nvidia-smi` 与阶段日志。Gate 5 和 Audit 的性能命令不属于本轮。

## 离线回归

在固定 Linux 环境及候选源码目录下使用以下命令，Gate 3 mock 的输出使用新临时目录。

```bash
python -m pytest -q tests/plugin/test_pd_receipt.py tests/plugin/test_pd_nixl.py
python -m unittest discover -s examples/inkling_pd/h100 -p test_round4.py -v
python -m unittest discover -s examples/inkling_pd/h100 -p test_qualification.py -v
python -m unittest discover -s round3-design -v
python examples/inkling_pd/h100/qualification.py gate3 --mock --out "$(mktemp -d)"
python -m pytest -q
```
