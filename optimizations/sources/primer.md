# Primer cost

Table excerpts from the supplied run report in its original language. Original report SHA-256: b0e2edea7a398fb5c566088dc74ba5687a4129aa1459971c0780280d52b77aa8.

### 2. 总判定

| 项 | 910B3 | 910B4 |
|---|---|---|
| status | **PASS** | **PASS** |
| 两轮 pair status | PASS / PASS | PASS / PASS |
| same_fixture | True | True |
| first_token_difference / primer_difference | None / None | None / None |
| 全部 checks | 全 True | 全 True |
| issues | 空 | 空 |

### 2. 总判定

| 项 | A | B |
|---|---|---|
| primer 命中 token | 0 | 0 |
| primer 计算行 / chunk | 4096 / 16 | 3072 / 12 |
| primer 发布页 | 256 | 192 |
| Target 命中 token / 计算行 | 3072 / 1024 | 3072 / 1024 |
| Target chunk / FIA | 4 / 384 | 4 / 384 |
| 生成 token | 128 | 128 |
| 排空后活跃块 | 0 | 0 |

### 910B3

| 轮 | 卡 | 顺序 | **primer_ms** | ttft_ms | tpot_ms | e2e_ms | primer+ttft | primer+e2e |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | A→B | 4528.80→3137.21 **−30.73%** | 914.18→850.53 −6.96% | 274.62→261.35 −4.83% | 35790.6→34041.4 −4.89% | **−26.74%** | −7.79% |
| 2 | 1 | B→A | 4127.46→3504.87 **−15.08%** | 833.28→912.25 +9.48% | 257.29→268.32 +4.29% | 33508.9→34989.5 +4.42% | **−10.96%** | +2.28% |

### 910B4

| 轮 | 卡 | 顺序 | **primer_ms** | ttft_ms | tpot_ms | e2e_ms | primer+ttft | primer+e2e |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | A→B | 4584.58→3382.50 **−26.22%** | 1036.42→1032.92 −0.34% | 270.58→268.59 −0.74% | 35400.0→35143.4 −0.72% | **−21.45%** | −3.65% |
| 2 | 1 | B→A | 4555.92→3384.26 **−25.72%** | 1033.15→1030.21 −0.28% | 251.27→275.41 +9.61% | 32944.0→36007.3 +9.30% | **−21.02%** | +5.04% |
