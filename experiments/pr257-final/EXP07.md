# EXP07 — Frozen candidate regression

Production and test source under review: 8388958292cc0fad05e630ef9bfb8dc3550108a2. Pinned vLLM 6b013f57739fd3d7d3d009921b5391b27825cc49. The CPU CI run used Python 3.12, CPU PyTorch 2.14.0 and the pinned source tree. No test selection or pass threshold was changed.

|Check|Result|
|---|---|
|Candidate pytest|569 passed, 200 skipped. See the skip inventory in full-ci.log.|
|Graph execution/metadata, runtime config and scheduler stages|137 passed.|
|Eligibility, as fixed|5 passed.|
|Same tests in an isolated tree with only the parent model_state.py|1 expected failure (qualified case), 4 passed. The reverted predicate falsely refused the real VarLoop layout.|
|Gloo, 2 and 4 processes|All ranks approved matching inventories and rejected both a missing backend and differing widths. The last worker exited with code 1 for a required replay failure; the peers exited with code 0 in the CPU control.|
|Fault hook unit test|1 passed. This exercises harness behavior without a GPU.|
|Qualification comparator mutations|7 comparator cases passed, including missing rank 3, receipt ordering and refusing stale or unrelated slot reuse or opposite signed zeros. The nine feature-gate controls also passed (16/16 harness cases).|
|Mypy 1.20.2|No issues in 18 source files.|
|Ruff 0.13.2, clang-format 23.1.3, documentation links and shell example syntax|Passed.|

The first SM86-container full run returned 563 passed, 6 failed, 200 skipped. All six configuration tests hit the CUDA wheel's device detection while no GPU was exposed. The CI source/CPU-wheel run above covers those tests. An initial negative-control invocation also imported the positive worktree through pytest's pythonpath option; the archived corrected negative control copies both the candidate tests and pyproject into the independent tree. The first attempts remain in the server archive.

The freeze has no production changes beyond the two-file eligibility-fix delta relative to the public PR. The model predicate and graph manager keep separate capability and runtime-speculation checks. The graph inventory uses the TP CPU group at capture; required replay binding failure propagates through the executor. No new collective was introduced in the production replay path by this experiment.

Checked the SHA-256 of all 41 tracked vllm_rlt files on the actual RTX execution host for both the candidate and upstream control against git show. Both matched. The separate source manifests are included in evidence/.

The independent abort-placeholder reproducer is deliberately outside the project regression suite. It reports one strict failure and one passing control on the frozen source. See EXP05-PLACEHOLDER.md. The final CPU rerun still has 569 passed and 200 skipped.
