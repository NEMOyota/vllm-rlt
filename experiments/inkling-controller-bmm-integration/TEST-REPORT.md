# Qualification on RTX 3080 TP2

| Test | Observed result |
|---|---|
| 01, 02, 08 configuration, isolation and scope | PASS CPU. Fifteen new cases relative to upstream. Default state retains native blend. Conflicting overrides and invalid deployment settings reject opt-in. |
| 03 lifecycle / compatibility | Rank reports identify the native or bound method on all 12 core layers. Check model-runs.json for each service. #266 targeted CPU suite passed 48 cases. |
| 04 controller semantics | PASS on two SM86 devices, 32 controller comparisons across streams 1 and 3, widths 6, 8, 129, 512, including the FP32 gain/forget projection. |
| 05 first operator | Native 117 of 384 BF16 results change on live rows between physical widths 6 and 8 on each rank. Integrated #69655 changes zero. Eager and graph replay agree with historical K4 on raw BF16 bits. The original checker mishandled dummy NaN comparison and its failed attempt is retained on the server. |
| 06 cross-shape CUDA Graph | PASS 786 cases, covering widths 1–128, 129, 256 and 512, two stream counts, three seeds and the row-position / input-update checks. Raw counters in operator/out/shapes.json. |
| 07 standalone | Default Graph, opt-in Eager and opt-in Graph completed 8-request waves on two ranks. Each service produced 704 free tokens and 704 fixed-history tokens. |
| 07 combined | Four joint services completed. Native exact vs padded diverged on 31/704 generated tokens and 84/96 full-vocabulary logit vectors. With BI BMM these fell to 0/704 and 0/96. Request 5, output index 55 changed from [30970, 1775] to [1775, 1775]. See free-0.json, free-1.json and long-state-comparison.json. |
| 09 serving | See PERFORMANCE-REGRESSION.md. |
| 10 software regression | Upstream 624 passed / 200 skipped, feature 639 / 200, experimental #257 integration 671 / 200. Ruff lint and format, Mypy, formatting and documentation checks passed. |

The 200 CPU-environment skips are retained on both base and feature. New H100 production-binding tests were not run. The archived H100 tests ran the historical patch.

Both TP2 ranks recorded 17,869 equal paired state snapshots with the production binding, including KV, the four convolution streams and residual state. Stage 38 in layer 6 had 117 down, 27,648 gain/forget and 3,033 post-blend mismatches with native BMM at physical widths 6 and 8. Both ranks had zero differences on those three outputs with the binding. See EXP-BMM-E2E.md and stage-1.json.

A separate untimed prefill diagnostic after the fixed-C1-0 formal windows observed B=1 and B=3 with M=129, 256 and 512 on both ranks. The captured input width was K=4608 for all twelve rank/shape entries. See operator/observed-controller-widths.json.

Fixed-KV performance collection completed all 54 planned windows. The 90% memory budget retains 18 measured windows and 36 marked NOT RUN. The latter budget has no qualified three-round performance result. The 3080 resident service was restored and answered its two-token generation check. See PERFORMANCE-REGRESSION.md for non-uniform workload-level changes and the scope of the JIT observations.
