# Single-request FIA

Table excerpts from the supplied run report in its original language. Original report SHA-256: 1200f39d17d42fd2cb68d3666394f185895397a1c685fa41372cfbd38481b0b4.

### TTFT 对比（median change %，delta=后者−前者；负=后者更快）

| case | 对比 | B3 轮/改善 | B3 % | B4 轮/改善 | B4 % |
|---|---|---|---:|---|---:|
| W1 | A_OFF→A_HIT | 2/1 | −23.49 | 2/1 | −21.33 |
| W1 | A_MISS→A_HIT | 2/1 | −20.99 | 2/1 | −21.50 |
| W1 | B_OFF→B_HIT | 2/2 | −7.33 | 2/2 | −9.89 |
| W1 | B_MISS→B_HIT | 2/2 | −36.66 | 2/2 | −37.10 |
| **W1** | **A_HIT→B_HIT** | **4/4** | **−19.11** | **4/4** | **−20.26** |
| W1 | A_MISS→B_MISS | 2/1 | +1.04 | 2/1 | +0.17 |
| W1 | A_OFF→B_OFF | 2/2 | −32.24 | 2/1 | −29.20 |
| W1 | B_OFF→B_MISS | 2/0 | +71.27 | 2/0 | +69.17 |
| W3 | A_OFF→A_HIT | 2/2 | −74.44 | 2/2 | −74.24 |
| W3 | A_MISS→A_HIT | 2/2 | −74.68 | 2/2 | −74.32 |
| W3 | B_OFF→B_HIT | 2/2 | −79.59 | 2/2 | −79.94 |
| W3 | B_MISS→B_HIT | 2/2 | −79.92 | 2/2 | −80.03 |
| **W3** | **A_HIT→B_HIT** | **4/4** | **−20.42** | **4/4** | **−21.20** |
| W3 | A_MISS→B_MISS | 2/1 | +0.26 | 2/1 | +0.61 |
| W3 | A_OFF→B_OFF | 2/1 | −0.37 | 2/1 | +0.46 |
| W3 | B_OFF→B_MISS | 2/1 | +1.62 | 2/0 | +0.48 |

### 算子审计（两机一致）

| 指标 | B3 A | B3 B | B4 A | B4 B |
|---|---:|---:|---:|---:|
| kv_gathers | 192 | **0** | 192 | **0** |
| q_gathers | 96 | **0** | 96 | **0** |
| output_scatters | 96 | **0** | 96 | **0** |
| paged_windows | 0 | 96 | 0 | 96 |
| fused_windows | 0 | 96 | 0 | 96 |
| block_table linked_device | 0 | 112 | 0 | 112 |
| trace window_ms | 383.4 | 308.6 | 461.7 | 348.2 |
| host_inclusive_ms | 833.1 | 592.5 | 1028.2 | 667.3 |
