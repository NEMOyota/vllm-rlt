# PR #257 review readiness

**Hold Ready for Review.** The opt-in candidate has successful real TP2/TP4 NCCL failure propagation, per-rank post-restart replay, matched forced-recovery controls and native TP1 state comparisons. The following decisions and evidence are still outstanding.

| Area | Remaining evidence or decision |
|---|---|
| Public head | PR #257 is still at 74cbb736. The tested eligibility fix is in 8388958. Decide whether to incorporate it, resolve the trial-merge conflict with upstream 7085121b in vllm_rlt/worker/cuda_graph.py, then requalify affected paths on the resulting commit. |
| H100 | Run EXP01 on four SXM GPUs and EXP05 on two. Historical H100 TP2 6/6 and prior performance measurements do not cover these assertions. |
| Async accounting | The aborted request retains one output placeholder after returning its KV and leaving the scheduler in both B and C. A CPU reproducer isolates the discarded sampling receipt. Decide on the scheduler fix and its regression scope. |
| Natural preemption and prefix | The TP2 synchronous small pool, the TP4 synchronous 100-block case with eviction and 168-block case without eviction, and the warm-prefix B/C pair show differences after prior execution geometry diverged. Establish causality using an aligned preceding trajectory. |
| Strict historical criteria | All four original strict criteria reproduced a free-generation difference. Independent matched controls passed within the recorded boundaries. The maintainer must decide whether this evidence meets the contract for free generation. |
| Cross-degree reference | Full logits exceed the preregistered relative-L2 tolerance against TP1 on TP2 and TP4, including four-row exact-width execution. Distinguish expected TP/model/backend behavior from further correctness defects. |

Keep TP padding opt-in. The experiment did not alter production source, merge the official PR, or repeat performance measurements.
