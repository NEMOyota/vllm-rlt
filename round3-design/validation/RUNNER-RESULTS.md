# 统一执行器发布前验证

**nemo-server 的无 GPU 容器中 13/13 项通过**，包含原有 7 项和新增 6 项。最终代码锁文件 SHA-256 为 `642072c4dd685714aadd37d711b6bccd11f97998679490697cf87d0d9e897ba3`。[服务器原始输出](runner-server-tests.txt)

| 检查 | 实际结果 |
|---|---|
| 原生 API mock | 捕获热路径 descriptor 顺序、传输 ID、PROC/DONE、取消后复查、实际字节；改错目标 ID 或页哈希会失败 |
| D worker CPU 张量 | 对 48 份合成 Conv 状态执行四臂，检查读屏障、独占拒绝、实际被调用算子的数据和恢复 |
| 语义比较放行 | 合成 safetensors 和完整 logits 下通过四臂对照；注入 logits 差异或无响应负对照后拒绝放行 |
| 生命周期 | 早释放、generation 不匹配由检查器拒绝 |
| 执行器 | Gate 3/4/5 dry-run、Full dry-run、mock 顺序推进和续跑均成功；覆盖篡改产物、修改配置及缺少前置 Gate |
| 档位与重映射 | Gate 3 14 个单元、Gate 4 三组、Core 126 个窗口、NIXL 20 个工况完成 mock 编排，Full 枚举为 384 个闭环窗口 |
| Linux 接口 | 成功导入本次 AuditScheduler 和 Observer。容器无 CUDA/NIXL，真实传输未执行 |
| Windows | 原有 7 项通过；新增 5 项通过，1 项因本机缺 safetensors 跳过。该项在服务器通过 |
 
容器镜像 ID 为 `sha256:3bb3a632f271219a4c16b50a5439f705b214c7f668a1f5e0928e1dd0d4ef41c5`。候选以只读方式挂载，使用普通用户、独立临时结果目录、禁用网络和 GPU。服务器原始输出 SHA-256 为 `d3b40e6eaa7aaaab13a60186ddd0c0a7b2ac6c7d02eb0e796eb7b9fd90f663cf`。

原始 513-token H100 Gate 3 保留 FAIL。新候选的 H100 dispatch、READ 在途取消窗口、真实页映射、完整服务运行和性能均待真机验证。按档位复现命令与尚未接通的能力见[执行手册](../../examples/inkling_pd/h100/QUALIFICATION-RUNNER.md)。
