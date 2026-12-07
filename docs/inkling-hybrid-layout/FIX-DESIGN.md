# 修复和边界

独立分支 fix/inkling-nixl-hybrid-layout，父提交 31225cf，已测代码提交为 `86e1f897465064f74d287639b8060f3d6d035576`。插件在 worker 初始化时用 vLLM 原生 create_kv_cache_views 和 meta 后备张量重建期望布局，不分配 GPU 载荷。每个层和 pass 必须在模型、transfer_groups、缓存字典和物理放置计划中各有唯一对应。实际视图与原生计划比较 dtype、设备、形状、块宽、层和块步长、storage 偏移、共享后备存储标识和最后一页末端。重复地址只有在各自的计划都吻合时通过。该检查仅在初始化时运行。

保留全部 96 个名字。原生 NIXL 继续注册底层 storage，按 region 和组产生描述符。P、D 使用各自的块表。没有在线重新分配、额外 collective 或对原生 vLLM 的修改。

另一个可独立复现的问题发生在验收客户端。读取 producer receipt 后，旧 run_one 用 native descriptor 覆写了业务 ticket，导致 D 收不到 rlt_pd_ticket。修复后只把 descriptor 用于遥测和内容检查，P、D 使用相同 ticket；有单元测试覆盖。按历史 launch.json 复用 UCX_TLS 和 UCX_NET_DEVICES 的配置。GPU 上首次使用这些客户端改动仍待验收。

独立提交同时包含诊断/验收工具。Gate 2 的全池 SHA-256 精确覆盖各目标物理页之外的字节；前后读回在诊断模式执行，使用 2 GiB 受控缓存。Gate 1、3、4 与性能配置不使用这个缩小的诊断预算。哈希和证据采集增加的 DtoH 流量须在传输路径判断和正式性能统计中分开。源代码在 source.tgz，增量 Git bundle 需要父提交 31225cf，patch 可直接 git am。
