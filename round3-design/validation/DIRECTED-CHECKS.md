# Directed qualification before the next H100 run

Scope is the qualification tools based on `1002783`. The production package matches `952f113`. The previous 513-token H100 Gate 3 remains **FAIL**. There are no GPU timings or new hardware results in this report.

| Offline check | Result |
| --- | --- |
| Worker, runner, archive and diagnostic tests | 12 passed, including a missing Core pass, missing consumer/output, wrong descriptor, post-close polling, shared-session corruption, fixed-history row order and audit launch selection |
| Historical design and harness tests | 7 passed |
| Repository tests using the CPU environment | 560 passed, 200 skipped |
| Dry-run | Startup 1, Gate 3 14, Gate 4 3, Gate 5 Core 126 / Full 384, audit pair 2, history 1, NIXL diagnostic 20 |
| Mock orchestration and byte-identical manifest on resume | Startup, Gate 3, Gate 4, Gate 5 Core, audit pair, NIXL diagnostic |
| New candidate on two H100s | Pending; start with the isolated startup gate |

The fake sampler test uses actual CPU tensors and checks a committed row alongside a partial prefill row. The failed-wave diagnostic fixture replays four request histories and detects the injected first differing logits digest. The CPU canary case uses two physical backing allocations, including two logical views sharing the first one. It exercises a target write and corruption on each allocation. Operator-output coverage fixtures do not exercise actual H100 kernel dispatch.

The shared-session corruption test modifies a sealed launch record and checks that every dependent window gets a new attempt while independent sessions remain reusable. The startup route fixture rejects an advertised transport, a write-only protocol and a missing receive counter. A real startup must still produce matching READ events, the selected GPU READ protocol and NVLink counter changes. Audit OFF/ON comparisons are supplemental and retain the individual latency distributions.

Raw results are under [directed](directed/). The CPU environment uses the pinned native source tree. Its `examples` package shadows this repository’s namespace package, so the test invocation added the current checkout’s `examples` directory to that namespace. The optional torchcodec import message in the runner log did not skip any runner test.

Follow the [hardware runbook](../../examples/inkling_pd/h100/QUALIFICATION-RUNNER.md) for SSD environment selection, frozen tool checks, failure diagnosis and resume.
