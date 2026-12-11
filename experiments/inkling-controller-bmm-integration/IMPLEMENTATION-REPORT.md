# Implementation

The feature is independently reviewable at 377bf408. Its production tree is unchanged since bfa6caf. The configuration key is rlt_inkling_batch_invariant_bmm. Only explicit true selects the plugin-local implementation. The runner verifies opt-in prerequisites before model execution. ModelState then configures the loaded message-controller layer instances before capture. No parameter, state-dict key, model registry entry, vLLM installation, scheduler or collective is replaced.

The implementation preserves native RMS normalization, projection aliases and direct FP32 output from the up projection. The model-state binder validates all layers before binding the first one. Tests include a second untouched instance and rejection of an existing override. See DESIGN.md for the upstream replacement plan and SOURCE-AUDIT.md for the pin.

## Draft purpose and test plan

Add an opt-in batch-invariant BF16 down projection for Inkling message controllers. The TP padding investigation in #257 isolated a pre-existing shape-dependent BMM. This patch integrates the vLLM #69655 kernel into Plugin2 at model-state initialization. It leaves the native controller active by default and makes no full-model determinism guarantee.

Review configuration rejection, weight alias preservation and isolation with the CPU suite. On SM86 inspect the archived TP2 tensors in eager and graph replay, then compare fixed-history and free-generation waves. Keep the historical integration, native down projection and new integration separate in serving comparisons. SM90 end-to-end numbers from the previous experiment qualify the historical integration only.

## Review and reproduction

Use the feature branch for independent review. The experimental integration branch is experiment/bi-controller-combined at 7fc1938. A source read-only mount at bfa6caf (standalone) or 1e276d1 (joint) was used on the GPU. Later commits in each corresponding branch add tests only. The two worktrees have separate graph and service results. GPU results in this report are for single-node BF16 SM86 TP2 and the frozen 657b53ba checkpoint. No upstream PR was opened.

The reproduction directory contains the host-specific runner snapshots. full-run.sh includes GPU reservation and service restoration for nemo-server. run-perf.sh records the original interleaved plan. run-fixed-final.sh limits the last reservation to repetition 2 of the fixed budget. report.py aggregates SSE arrival data, jit-events.py reads the native runtime monitor, and scope.py records every measured and unrun window. Run these on copies of the raw evidence. The workload client and frozen inputs are inherited from the archived qualification kit.

The 90% memory-budget series stopped after its first repetition at the owner's request. The original queue exited 143 at that boundary. The current fixed-KV service completed its timed windows and route diagnostic before the queue stopped. The scheduler restored the original service and reserved GPU 2/3 anew for the final fixed-KV repetition. Each implementation starts a fresh service for each repetition. This restart boundary is part of the experimental record.

The standalone change is ready for independent Draft review as an opt-in numerical feature. The measured performance spread, remaining client-tail variability and historical-only status of H100 evidence belong in the PR. The data do not support a default-on change or a claim that all serving overhead is zero.
