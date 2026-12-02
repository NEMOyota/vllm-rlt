# B3 delayed-delivery control

Table excerpts from the supplied run report in its original language. Original report SHA-256: 27f5e09df284057434914b846b5c64967a96da9e493f34e78bbb20ba5202ee21.

### 1. 结论

| 臂 | 状态 | pytest | exit |
|---|---|---|---|
| A（上游 4821d47） | **PASS** | 1 PASS / 0 FAIL / 0 SKIP | 0 |
| B（候选 7bf4733） | **PASS** | 1 PASS / 0 FAIL / 0 SKIP | 0 |

### 2. 两臂逐步轨迹（完全一致）

| step | action | phase | loop_count | loops_done | gen_ids | pending_coda | first_ticket_pending | held_event_sync_attempts |
|---|---|---|---|---|---|---|---|---|
| 1 | step | prefill | 4 | 4 | [] | 0 | false | 0 |
| 2 | step | coda | 0 | 4 | [] | 1 | false | 0 |
| 2 | hold_host_delivery | coda | 0 | 4 | [] | 1 | **true** | 0 |
| 3 | step | prelude | 0 | **0** | [] | 1 | true | 0 |
| 4 | step | recurrent | 1 | **1** | [] | 1 | true | 0 |
| 5 | step | recurrent | 1 | **2** | [] | 1 | true | 0 |
| 6 | step | recurrent | 1 | **3** | [] | 1 | true | 0 |
| 7 | step | recurrent | 1 | **4** | [] | 1 | true | 0 |
| 7 | restore_host_delivery | recurrent | 1 | 4 | [] | 1 | true | 0 |
| 8 | step | coda | 0 | 4 | **[63]** | 1 | false | 0 |
| … | … | … | … | … | … | … | … | … |
| 15 | finished | — | — | 4 | [63,8,44] | 0 | false | 0 |
