# Independent-process W1 control

Table excerpts from the supplied run report in its original language. Original report SHA-256: abbd2d99641f949d15539dec975321639989e7d97e603f19b6c920ee23d0a323.

### 1. 总判定

| 项 | 910B3 | 910B4 |
|---|---|---|
| status | **PASS** | **PASS** |
| speed_screen | **NO_NEAR_2X_OBSERVED** | **NO_NEAR_2X_OBSERVED** |
| full_output_agreement | True | True |
| issues / missing_cards / overlapping_cpu_masks | 空 | 空 |
| exit_codes | 全 0 | 全 0 |
| target 限流 (nr_throttled/throttled_us) | 全 0/0 | 全 0/0 |
| 共享 target 窗口 | 24.80s | 24.27s |

### 2. 重点核对：重复组跨卡差异

| 重复组 | 卡 | B3 TTFT | B3 比值 | B4 TTFT | B4 比值 |
|---|---|---|---|---|---|
| B_OFF | 卡1 | 226.10 | **1.020** | 255.30 | **1.004** |
| B_OFF | 卡6 | 221.75 | | 254.17 | |
| B_MISS | 卡3 | 235.75 | **1.025** | 245.61 | **1.027** |
| B_MISS | 卡7 | 229.98 | | 239.09 | |

### 3. 五项性能对比（TTFT，两机输出完全一致）

| comparison | B3 变化 | B4 变化 |
|---|---|---|
| single_hit_fia（A_HIT→B_HIT） | **−20.02%** | **−38.53%** |
| dispatch_off（A_OFF→B_OFF） | −3.35% | +5.69% |
| dispatch_miss（A_MISS→B_MISS） | +1.32% | +0.30% |
| cache_miss_cost（B_OFF→B_MISS） | +4.27% | −3.79% |
| cache_hit_benefit（B_OFF→B_HIT） | −4.28% | −16.84% |
| repeat_B_OFF（卡1→卡6） | −1.92% | −0.44% |
| repeat_B_MISS（卡3→卡7） | −2.45% | −2.66% |

### 4. 整卡离散（all_target）

| 机器 | 最慢卡 | 最快卡 | max/min | 判据 |
|---|---|---|---|---|
| B3 | 卡0 A_OFF 36.82s | 卡6 B_OFF 31.01s | 1.188 | <1.8，不触发 |
| B4 | 卡2 A_MISS 37.02s | 卡5 B_HIT 31.96s | 1.158 | <1.8，不触发 |
