# Offline evidence

The qualification tests use CPU arrays, a real loopback HTTP/SSE fixture, and a mocked rank-local binding with the pinned production fallback. The Gloo log is a two-process CPU control. None is a CUDA graph, TP2 NCCL recovery or H100 benchmark result.

The default Cloud device autodetection left six CLI tests unable to infer a device. Selecting CPU alone left nine Dory cases without an active Triton driver. Both original runs are preserved. Re-running the unmodified Head with the repository CPU CI environment (CUDA_VISIBLE_DEVICES empty, VLLM_TARGET_DEVICE=cpu, VLLM_PLUGINS empty, OMP_NUM_THREADS=1) produced the final result in full-ci.log. The 94 targeted cases are part of the full suite.

Dry-run JSON files contain actual service arguments and execution order, with a placeholder port. No service was launched for these plans.

The updated harness.log and full-ci.log were produced when rechecking the historical scheduling changes. The Gloo control was rerun on the pinned Head. Older optional-environment failures are retained for provenance. The shared and independent plans show separate validation windows. same-kv-plan.json and roomy-plan.json are standalone research dry-runs. The kernel-table parser and injected fallback are CPU controls only. Device attachment, active collective observation and recovery need a disposable H100 instance.
