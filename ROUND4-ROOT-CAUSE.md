# H100 Round 4 正确性调查

**结论：Gate 5 暂缓。** 注册凭据修复已有 Linux CPU 回归，仍须验证真实注册更换与后续 READ。C8 已定位到 prefill 采样点的物理几何失配，第一个产生误差的计算算子尚未确定。

## 证据边界

Round 3 工具为 `41594fadd96623de008831b4a3f88514250f0bfd`，RLT 生产基线为 `952f113e6d1c4d4090db0106ebac13e62944751b`。原始网络卷目录为 `/workspace/results/h100-pd-41594fa`。Windows 证据包 `qualification-summary.tgz` 的 SHA-256 为 `7e9098389ab1a23bcd702304793fe8d0ab84b571f9dc9fa3f09fbdc2b98c5f9`。

硬件冻结记录显示 H100 80GB × 2、NV18、torch 2.14.0+cu130、CUDA 13.0、vLLM 0.35.0rc0。归档清单指向 vLLM `6b013f57739fd3d7d3d009921b5391b27825cc49`，模型 revision 为 `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`。从离线归档解出的 `base_worker.py`、`pull_worker.py` SHA-256 分别以 `2b513ba6cc4f`、`252ab7040b02` 开头。两文件与 H100 安装锁和 nemo-server 实际测试镜像完全一致。没有在停机后重新读取 H100 容器盘。

## A. 正确的注册身份与租约

Round 3 的 `gate4/lifecycle-1796703519669759034/error.txt` 记录了 `generation descriptor accepted`。过期时间对照已被拒绝。错误代次是有效整数，RLT 的存在性检查放行了它。Gate 4 对本项目“仅生产端签发的本地票据”这一契约是合理的；上游协议本身并未承诺为每张票据验证代次的真实性。

| 问题 | 固定源码与原始证据支持的结论 |
|---|---|
| 权威代次 | `NixlBaseConnectorScheduler.set_xfer_handshake_metadata` 比较按 PP/TP rank 编码的握手 payload。某个 rank 的内容变化会递增计数；重复发布相同内容不会递增。P 的 pull scheduler 把实际计数写入导出的 transfer 参数。 |
| 握手带回什么 | `NixlHandshakePayload` 包含兼容性哈希及编码后的 agent metadata。`NixlAgentMetadata` 有引擎标识、区域和布局信息，缺少可用于对照票据的权威代次。握手返回成功不等价于该票据已获授权。 |
| D 用这个数做什么 | Pull worker 将值用于判断是否刷新已缓存的远端注册。该记录来自请求，在异步握手完成之前更新；小于或等于缓存值的请求不会仅因代次比较触发刷新。这解释了旧测例为何被接受，也说明未证实的较大值可能压过后续真实变化。Round 3 没有实测到旧页被读取或内存损坏。 |
| 取消和清理 | `_ensure_handshake` 按引擎共享 future；`_background_nixl_handshake` 完成回调可晚于原请求取消。RLT 对已提交接收持有页直至原生终态。`_cleanup_remote_engine` 会释放远端描述符和 agent；该路径本身不能作为所有在途操作已经静默的证明。 |

修复仅作用于单宿主 Inkling NIXL。P 在持有原生发送租约时为票据、token 历史、布局及完整 transfer 参数生成证明。D 在 claim 以及本地分配成功、即将交给原生连接器时，直接查询 P。P 对照自己当前的生产端代次；同一证明只能 claim 一次。持有旧代次 READ 时，新代次接收等待。正常完成后回收证明。校验使用同用户的 Linux 本地套接字，因此服务部署需要共享网络命名空间、UID 和 handoff root。

初轮修复的重新注册回归还发现一个清理错误：上游会为分配前取消排队一个空块通知并保留 request 引用。立即清空引用中的 transfer 参数会让下一次构造 connector metadata 触发断言。修正后，合法通知独立保留它需要的元数据；已过时代次不会发起清理 READ 或通知，D 停止其心跳，P 依原生租约到期回收。

| 控制项 | CPU 或源码证据 | 双 H100 待证 |
|---|---|---|
| 正确、过期、未来代次 | 正确票据可继续；未签发的代次被拒；拒绝后原合法票据仍可用 | 真实 submit、DONE 及拒绝前后资源 |
| 已消费或已退休票据 | 一次性 claim、发送端退出及同代次重启测试；两个同时 claim 只有一个成功 | 并发压力下的完整资源计数 |
| 真正的注册变化 | 调用固定版 scheduler 的实际 metadata 编码与发布方法；排队旧请求失败，合法后继可接收 | 同一 P 引擎真实重注册、后继 GPU READ |
| 错误代次后合法变化、混合代次 | 不可信票据在交给 worker 前被拒。CPU 用例覆盖更新后重新签发及单次所有权 | 原生混合在途操作、取消后的异步回调和远端 agent 回收仍需设备证据 |

对原始拒绝缺口与排队清理断言的定位置信度高。对重注册期间进行中的 GPU 访问的安全性，CPU 结果不能代替真机。此修复没有改变共享 vLLM 的通用 NIXL 协议。

## B. C8 的首个已观测差异

回读全部固定历史采样行，逐一校验请求 ID、逻辑行号、32 个强制 token 及观察点唯一性。比较时先把不同服务分配的请求 ID 映射回原始提示行号。**256/256 对样本的“有序逻辑请求列表 + 填充后 token 数”不同，156/256 对 logits 摘要不同，2/256 对自然采样 token 不同。** 这个统计描述 sampler 几何；投影算子的真实几何需要单独测量。

- 第一处不同是原始请求 7、零基 position 127。两端角色均为 prefill。参考端 8 个请求、11 个填充后 token，P/D 端 1 个请求、128 个填充后 token。两端选中 82。
- 自由生成时请求 1 在零基输出位置 16 出现 220 / 150644，请求 4 在位置 5 出现 68583 / 799。C1 的 1 个请求及 C4 的 4 个请求均与对照匹配。
- 参考请求最多生成 32 token，而 P 生成 1 个、D 生成 31 个。固定历史控制了 token，但不同服务接收请求的时刻、组批、分块和请求行序仍可不同。两端启动参数均为 eager、greedy、TP1。原始日志没有完整 Q/K/V、MLP、Short Conv 和 FP32 logits，不能反推原始最大误差、top-2 margin 或首个出错的 kernel。
- nemo-server 保存的 3080 TP2 历史记录也有物理宽度影响 BF16 的先例。架构、TP 拓扑及批次均不同，本轮没有将其作为 H100 根因证明。

新诊断使用原始第 7 条提示在 C1 和 C8 各跑一次自然生成和固定历史，按实际采样行保存完整 FP32 logits、请求排序、输入 token、logits indices、填充宽度和 scheduler spans。在能建立物理行映射时，分别记录各阶段的投影与激活，并用同一组真实 operands 在同一 prefill 设备回放首层原生 QKV 投影，比较完整批次和单行。保留算子返回 dtype、kernel 名和数值指标。缺少行映射或公共 operands 时，对应项保留 BLOCKED。这个算子控制还不能证明整条模型轨迹的 batch invariance。

模型生产计算保持原实现。若匹配输入的投影回放仍有差异，再单独检验归约精度、适用的 split-K、逐请求 QKV 及输出投影。当前单宿主生产 handoff 要求 eager；CUDA Graph 对照需要独立适配。吞吐测试不能代替上述定位。

## Gate 3 与放行

Round 3 的 Gate 3 为 14/14 PASS。修复提交保留原 14 项计划，以及有效通道、padding、P/D 物理页、非目标页 canary、完整 logits 和自由生成的区分。Round 4 的 mock 只验证编排；硬件判定仍须写在新的结果目录。完整 Gate 4、真实重注册及 C8 原因确认之前，Gate 5 与 Audit 性能对照保持暂停。


## 定向测试与判定

代码快照为 `8cb97bf`。在 nemo-server 上复用与 H100 记录匹配的 vLLM 镜像，容器仅可读 NVIDIA 设备标识，CUDA 计算设备对测试进程不可见。运行时为 Python 3.12、PyTorch 2.14.0+cu130、vLLM 0.35.0rc0。仓库 pytest、H100 编排 unittest 和模拟 Gate 3 分别计数，部分覆盖重叠。

全仓 pytest 为 **566 passed，200 skipped**。NIXL 定向回归 **27 passed**，原资格运行器 **12 passed**，设计回归 **7 passed**，Round 4 诊断 **5 passed**。Gate 3 模拟运行 14/14 PASS。详见交付件 `round4-verified-logs.tgz`。

| 问题 | 根因 | 修复或对照 | CPU 验证 | 双 H100 验证 | 状态 |
|---|---|---|---|---|---|
| 注册凭据与清理 | D 接受了未经 P 确认的注册代次；取消清理还可能在原生调度器消费前丢失元数据 | P 按活跃租约签发，D 在接纳和提交前核验；保留有效清理元数据 | 注册、重放、取消、后继请求和原生调度器回归 | 待验证实际重注册、后继 READ、在途取消与回收 | 代码已修复，硬件待验 |
| C8 自由生成分歧 | 已确认首个差异在 prefill，历史两端没有相同采样几何；首个致因算子未定 | 同批次顺序、相同输入和单 token 预算的独立 C8 对照，加上四臂自然生成和固定历史采集 | 对照器区分几何不匹配、logits 差异和逐位一致 | 待采集对齐后的 FP32 logits、算子输出与 dispatch | 原 Gate 4 仍 FAIL |

最小同批次对照只对 position 127 作出判定。整条 32-token 轨迹的逐算子物理几何和精度归因仍待 H100 数据。原始 256 对采样对账可在交付目录的 `c8-attribution.json` 复查。
