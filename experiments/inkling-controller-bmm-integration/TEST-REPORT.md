# Qualification on RTX 3080 TP2

| Test | Observed result |
|---|---|
| 01, 02, 08 configuration, isolation and scope | PASS CPU. Fifteen new cases relative to upstream. Default state retains native blend. Conflicting overrides and invalid deployment settings reject opt-in. |
| 03 lifecycle / compatibility | Rank reports identify the native or bound method on all 12 core layers. Check model-runs.json for each service. #266 targeted CPU suite passed 48 cases. |
| 04 controller semantics | PASS on two SM86 devices, 32 controller comparisons across streams 1 and 3, widths 6, 8, 129, 512, including the FP32 gain/forget projection. |
| 05 first operator | Native 117 of 384 BF16 results change on live rows between physical widths 6 and 8 on each rank. Integrated #69655 changes zero. Eager and graph replay agree with historical K4 on raw BF16 bits. The original checker mishandled dummy NaN comparison and its failed attempt is retained on the server. |
| 06 cross-shape CUDA Graph | PASS 786 cases, covering widths 1–128, 129, 256 and 512, two stream counts, three seeds and the row-position / input-update checks. Raw counters in operator/out/shapes.json. |
| 07 standalone | Default Graph, opt-in Eager and opt-in Graph completed 8-request waves on two ranks. Each service produced 704 free tokens and 704 fixed-history tokens. |
| 07 combined | See model-runs.json and the stage and state comparisons when available. A zero client exit alone does not establish state equality. |
| 09 serving | See PERFORMANCE-REGRESSION.md. |
| 10 software regression | Upstream 624 passed / 200 skipped, feature 639 / 200, experimental #257 integration 671 / 200. Ruff lint and format, Mypy, formatting and documentation checks passed. |

The 200 CPU-environment skips are retained on both base and feature. New H100 production-binding tests were not run. The archived H100 tests ran the historical patch.
