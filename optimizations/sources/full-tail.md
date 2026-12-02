# Full-tail publication

Table excerpts from the supplied run report in its original language. Original report SHA-256: 5e06492d279a28c18083470db839b5cc6654d1c21e13c0f220f09c21130fb826.

### 2. 总判定

| 项 | 910B3 | 910B4 |
|---|---|---|
| status | **PASS** | **PASS** |
| 两轮 pair status | PASS / PASS | PASS / PASS |
| same_fixture | True | True |
| first_token_difference | None | None |
| primer_difference | None | None |
| 全部 checks（10 项） | 全 True | 全 True |
| issues | 空 | 空 |
| 权重指纹 config/model | 一致 | 一致 |

### 910B3

| 轮 | 卡 | 顺序 | primer_ms | **ttft_ms** | tpot_ms | e2e_ms |
|---|---|---|---|---|---|---|
| 1 | 0 | A→B | 3160.58 → 3075.41（−2.69%） | **1092.17 → 832.11（−23.81%）** | 255.77→251.84（−1.54%） | 33575.5→32815.7（−2.26%） |
| 2 | 1 | B→A | 3069.76 → 3272.96（+6.62%） | **1060.01 → 877.87（−17.18%）** | 252.87→252.72（−0.06%） | 33174.2→32973.6（−0.60%） |

### 910B4

| 轮 | 卡 | 顺序 | primer_ms | **ttft_ms** | tpot_ms | e2e_ms |
|---|---|---|---|---|---|---|
| 1 | 0 | A→B | 3462.60 → 3387.88（−2.16%） | **1256.85 → 1033.63（−17.76%）** | 284.30→270.64（−4.81%） | 37363.2→35404.7（−5.24%） |
| 2 | 1 | B→A | 3507.87 → 3423.36（−2.41%） | **1254.22 → 1035.34（−17.45%）** | 281.69→277.79（−1.38%） | 37029.2→36315.3（−1.93%） |
