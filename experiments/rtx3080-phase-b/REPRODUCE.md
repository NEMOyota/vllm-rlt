# 复现 Phase B

确认 Git 版本、model revision、vLLM、CUDA、torch、目标 GPU、拓扑和可用显存。解压实验包后可从原始 HTTP 时间戳和 rank 采样离线重算。原始输出有预热轮和单独的诊断窗口，只汇总 round 0、1、2 的未插桩服务窗口。

```bash
python3 aggregate.py
python3 states-b.py
python3 render-b.py
```

第二步需要 NumPy。现有 3080 镜像可以无网络、无 GPU 运行该步。rank-control.py 使用与候选匹配的 vLLM、PyTorch 和 Gloo。H100-PLAN.md 描述独立的 Hopper 步骤。不要将含有开发用 collective_rpc 和 pause 接口的实验服务暴露到公网。

Git 补丁相对 780454b。如果已有 Phase A 快照，仅应用 phase-b.patch。若要保留每个提交的作者和提交说明，使用 series.mbox。使用 feature.bundle 可保留准确的提交 ID 和分支祖先。

```bash
git switch -c verify-tp-safe-padding 780454b
git am --3way series.mbox
```

原始服务器调度保存在 driver.sh，其恢复逻辑绑定当时的容器。独立复现实验使用下列入口，在没有服务占用的 GPU 上逐组运行。该入口只管理它创建的实验容器。GPU、镜像和 checkpoint 路径通过环境变量指定。需要 Requests、Docker、NVIDIA Container Toolkit。

```bash
export MODEL_DIR=/absolute/path/to/checkpoint
export TP2_GPUS=2,3 TP4_GPUS=0,1,2,3
bash run-idle.sh
```

Dockerfile 以实验机现有的 inkling-plugin:chunk-Bmzm3X 为基础镜像，其中已经安装匹配的编译扩展。原生镜像默认使用 inkling-native:0.35.0rc0-sm86-rsz7yh-dev。可设置 NATIVE_IMAGE 指向相同 vLLM 版本及相同模型实现的本地镜像。在另一台机器上应先按上游说明构建对应架构的扩展，并替换 Dockerfile 的基础镜像。保存的完整源码和独立 H100 构建材料随包提供。每次运行均创建新目录和容器，保留原始结果。

## 数据口径

固定显存预算按每卡 0.90 运行；固定 KV 的独立实例额外设定 3,072 blocks，关闭 extensible KV 并核对引擎实际公布的 KV token 数。A/C 与 B/D 之间分别重新启动。重跑 Phase A 的 fixed reference 另用 eb2cd19 的源码构建。所有冷启动使用新建 XDG_CACHE_HOME；镜像内预装的框架和系统文件缓存按原样保留。每个实例先预热，再运行三轮正式流式请求。Azure 窗口的请求时间和原始长度随每轮数据保存；诊断窗口独立。

trace 中 per-op、per-rank stage 或 CUDA kernel 不能互换计数。读取成本数据库时先选择 at_target，再按路径、rank、op 和 depth 分组。主测试结束后用 acceptance.py 重验实际覆盖，用 package-results.py 生成 SHA-256 明细及原始证据包。报告中的启动和故障时间仅对应本次机器及其固定软件版本。

原始 Phase A 目录为 /home/nemo/experiments/rlt-tp-padding.Mo1Jfk。Phase B 的预跑在 /home/nemo/experiments/rlt-padding-B.JUYpcu。结果汇总只读取最终提交的独立运行目录；Phase A 开销对照另存 reference-fixed-tp*，并显式标记各自提交。t2cost 的初版探针漏计 Coda 的已捕获 event，t2cost-repeat 用修正映射重测。t2pressure 是接口阻塞和观测器兼容性复现，t2pressure-repeat 是修正后长跑。旧记录与修正后记录均保留。

目录中的原始标签 A/B/C/D 代表派发策略。实验脚本在实例无正在运行的请求时切换已捕获宽度的可用集合，保留预填充和两个策略的内存分配。所有 Graph 在实例启动时完成捕获。

压力窗口默认持续 600 秒，再排空已提交请求。额外客户端根据实际 KV 使用率逐步加压，其请求和输出独立保存。复现时可设置 PRESSURE_SECONDS=3600 做一小时扩展测试。

作者在双卡阶段要求提前利用空闲卡。pair01-t2fixed* 在 GPU 0/1 单独复测 A/B/C/D，主 TP2 实例使用 GPU 2/3。两组拓扑均为 NODE，原始设备 UUID、逐三秒 GPU 使用、容器重叠和 CPU 物理核分配见 pair01-start-hardware.txt、pair-overlap.csv、pair-cpu-assignment.jsonl。两组使用相同的 3,072 块，并分别统计三轮。固定显存预算主矩阵仍为原先依次运行的独立实例。并发实验可能共享主机内存和 PCIe 根节点资源，跨组、跨时段差距应保留这一限制。
