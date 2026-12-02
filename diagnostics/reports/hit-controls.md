# B3 Prefix-HIT 六项对照实验报告（48caa23）

三卡并行（卡3/2/0），每卡 C0（MISS、FIA 关）与 D0（HIT、FIA 关）独立进程；C1/D1 直接读原验收数据。

## 结果总表

| 卡 | case | seed | target | 位置 | C0 | D0 | C1 | D1 | finding |
|---|---|---|---|---|---|---|---|---|---|
| 3 | c4_h1 | 421559278 | target-3 | 1 | 532 | **30** | 532 | **30** | same_hit_divergence_with_paged_fia_disabled |
| 2 | edge_p17 | 355234819 | target-0 | 4 | 447 | 447 | 447 | **302** | hit_divergence_only_with_paged_fia_enabled |
| 0 | total512_p128 | 114281796 | target-0 | 9 | 302 | 302 | 302 | **447** | hit_divergence_only_with_paged_fia_enabled |

## 逐 case 明细

### c4_h1 / 421559278 / target-3（卡3，pool_blocks=200）
- 四臂：C1 hits=[0,0,0,0] rows=576 fia=0 →532；D1 hits=[128,0,0,0] rows=448 fia=96 →30；C0 hits=[0,0,0,0] rows=576 fia=0 sdpa=1536 prefill_sdpa=96 chunks=4 →532；D0 hits=[128,0,0,0] rows=448 fia=0 sdpa=1824 prefill_sdpa=384 chunks=4 →30。
- 比较：**C0/C1 完全一致（equal=true）**；**D0/D1 完全一致（equal=true）**；C0/D0 与 C1/D1 均分歧于 pos1 532→30，差异位 [1,2]。
- 结论：**关闭 FIA（D0 走 SDPA，fia=0）后分歧依旧复现**。c4_h1 的翻转与 Paged FIA 无关，是命中后 prefill 路径（D0 的 sdpa 调用 1824 vs C0 的 1536、prefill_sdpa 384 vs 96）本身引入的数值差异。且翻转请求 target-3 自身命中 0，命中发生在 req0。

### edge_p17 / 355234819 / target-0（卡2，pool_blocks=24）
- 四臂：C1 hits=[0] rows=25 fia=0 →447；D1 hits=[16] rows=9 fia=96 →302；C0 hits=[0] rows=25 fia=0 sdpa=1536 prefill_sdpa=96 →447；D0 hits=[16] rows=9 fia=0 sdpa=1536 prefill_sdpa=96 →447。
- 比较：**C0/D0 完全一致（equal=true）**；C1/D1 分歧于 pos4 447→302，差异位 [4,8,12,16]。
- 结论：**关闭 FIA 后分歧消失**，仅 FIA 开启（D1）时复现。edge_p17 的翻转由 Paged FIA 路径触发。

### total512_p128 / 114281796 / target-0（卡0，pool_blocks=264）
- 四臂：C1 hits=[0] rows=512 fia=0 →302；D1 hits=[128] rows=384 fia=96 →447；C0 hits=[0] rows=512 fia=0 sdpa=1536 prefill_sdpa=96 →302；D0 hits=[128] rows=384 fia=0 sdpa=1536 prefill_sdpa=96 →302。
- 比较：**C0/D0 完全一致（equal=true）**；C1/D1 分歧于 pos9 302→447，差异位 [9,13]。
- 结论：同 edge_p17，**关闭 FIA 后分歧消失**，仅 FIA 开启时复现。

## 关键判断

1. **c4_h1 与另两个 case 的机制不同**：c4_h1 在 FIA 关闭时仍翻转（C0≠D0），说明其分歧来自命中后的 prefill 分块/调用路径本身（D0 的 SDPA 调用数明显增多），不是 Paged FIA；edge_p17、total512_p128 在 FIA 关闭时完全一致（C0=D0），翻转严格依赖 Paged FIA。
2. **C 臂复现性完全通过**：三个 case 的 C0/C1 全部 equal=true，说明原验收数据的冷启动侧可逐位复现。
3. **D 臂复现性**：c4_h1 的 D0/D1 equal=true（FIA 开关不影响其翻转结果）；edge_p17、total512_p128 的 D0/D1 分歧即原翻转本身，符合"仅在 FIA 开启时出现"。
4. 三卡并行、独立进程、权重指纹/卡号/CPU 亲和性/历史命中/翻转签名均校验通过，`issues` 全空，`controls_complete=true`。

Source report SHA-256: 451a9fd4a2d8ac2d1eebed254fd4a33c8ccb0b53e5f9694e1768f25a4bea1539
