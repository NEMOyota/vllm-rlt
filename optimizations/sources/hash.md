# Incremental prefix hash

Table excerpts from the supplied run report in its original language. Original report SHA-256: b794cf95cd2bd7da4392b4bafec1d7152f9795ed318d262e2910ff8a799ba77b.

### 1. 总判定

| 用例 | 910B3 | 910B4 |
|---|---|---|
| W3 status | **PASS** | **PASS** |
| W4 status | **PASS** | **PASS** |
| structural_issues | 空 | 空 |
| output_differences | **0** | **0** |
| 命中/Prefill 行/FIA 两臂一致 | 一致 | 一致 |

### 2. 结构核对（两臂完全一致）

| 用例 | 臂 | 命中 token | Prefill 行 | FIA |
|---|---|---|---|---|
| W3 | A/B | 3072 | 1024 | 384 |
| W4 | A/B | 3072×32 | 32768 | 3072 |

### 3. 核心机制：hash 计算量大幅下降

| 用例 | 臂 | poll_prefixes hashes | publish_generated hashes | poll 耗时 | pubgen 耗时 |
|---|---|---|---|---|---|
| W3 | A | 928 | 263 | 4.55ms | 1.16ms |
| W3 | B | **（增量，无全量计数）** | **7** | **0.02ms** | **0.26ms** |
| W4 | A | 29696 | 8416 | 120.87ms | 30.84ms |
| W4 | B | **8192** | **224** | **53.91ms** | **4.43ms** |

### 4. TTFT 与吞吐

| 用例 | 机 | A TTFT | B TTFT | saved | 吞吐变化 |
|---|---|---|---|---|---|
| W3 | B3 | 918.84 | 847.62 | **+71.23ms（+7.75%）** | +7.91% |
| W3 | B4 | 1033.37 | 1035.35 | −1.98ms（−0.19%） | −4.63% |
| W4 | B3 | 144025.74 | 143831.20 | **+194.54ms（+0.14%）** | +0.15% |
| W4 | B4 | 263877.22 | 264288.00 | −410.78ms（−0.16%） | −0.16% |
