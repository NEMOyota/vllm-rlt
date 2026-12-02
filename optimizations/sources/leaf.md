# Dependency-aware eviction

Table excerpts from the supplied run report in its original language. Original report SHA-256: 30cbc9531de9e6565f3a5d58fb85376c394df7ffdc371d7dcbad641e205182d9.

### 1. 总判定

| 项 | 910B3 | 910B4 |
|---|---|---|
| status | **PASS** | **PASS** |
| 两轮 pair status | PASS / PASS | PASS / PASS |
| same_fixture | True | True |
| same_revisit_input | True | True |
| 三处首分歧（donor/pressure/revisit） | 全 None | 全 None |
| 12 项 checks（每臂） | 全 True | 全 True |
| issues | 空 | 空 |
| repeat_differences | 空 | 空 |

### 2. 核心机制核对

| 臂 | 实际回收物理块 | 淘汰页 | entries_after | reachable | unreachable | 存活 donor 位置 | 重访命中 token | 重访 Prefill 行 |
|---|---|---|---|---|---|---|---|---|
| **lru** | **8** | 2 | 10 | 6 | **4** | P3,P4,P5,P6 | **0** | **104** |
| **leaf** | **8** | 2 | 10 | 10 | **0** | P1,P2,P3,P4 | **64** | **40** |

### 4. 同卡 TTFT

| 机 | 轮/卡/顺序 | lru TTFT | leaf TTFT | 节省 |
|---|---|---|---|---|
| B3 | r1 卡0 lru→leaf | 234.75 | 219.43 | **+15.33ms（+6.53%）** |
| B3 | r2 卡1 leaf→lru | 223.11 | 230.93 | −7.81ms（−3.50%） |
| B4 | r1 卡0 lru→leaf | 245.80 | 235.29 | **+10.51ms（+4.28%）** |
| B4 | r2 卡1 leaf→lru | 223.08 | 238.00 | −14.91ms（−6.69%） |
