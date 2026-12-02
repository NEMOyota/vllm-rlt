# Regression results

Historical NPU suites on each chip: upstream 43 passed and one failed; candidate 66 passed and one failed. The recorded upstream and candidate failure is the delayed-delivery assertion. A separate test-only replay passed on B3 for both runtimes; a corrected B4 replay is unavailable. Original suite status stays FAIL.

| Check | Checkout | Result |
| --- | --- | --- |
| Full CPU baseline | 4821d47 | 1308 passed, 0 failed, 916 skipped |
| Full CPU acceptance checkout | adbb3c3 | 1486 passed, 0 failed, 939 skipped |
| Targeted CPU | adbb3c3 | 396 passed, 57 skipped |
| Full CPU cleaned tree | 9eb869d | 1434 passed, 0 failed, 0 errors, 940 skipped; 2374 collected |
| Ruff lint, Ruff format, pre-commit | 9eb869d | All passed. 167 tracked Python files were formatted; pre-commit ran the full CPU suite again. |
| Final PR targeted NPU | 145e71f | 910B3 and 910B4 each collected and passed 29/29, with zero failures, errors or skips. Both pytest processes exited 0. [Timing and evidence from each device](final-npu/README.md) |

The full Git tree agrees between the CPU-validated revision and final head. The historical acceptance checkout includes harness tests and therefore has a different CPU denominator. [Counts](cpu-results.csv) · [Historical and final NPU outcomes](npu-results.csv) · [Per-test NPU outcomes](npu-pytest-nodes.csv) · [Clean-tree JUnit node export](final-cpu-nodes.csv) · [29 selected tests](selected-npu-tests.txt) · [Delayed-delivery evidence](../diagnostics/regression-assertion.md)
