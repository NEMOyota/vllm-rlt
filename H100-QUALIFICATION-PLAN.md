# Inkling Direct 1P1D on H100 SXM

The qualification target is one host, the same Mini VarLoop checkpoint on P and D, full three-pass greedy decode, eager BF16, sync scheduling, equal TP, and private loopback HTTP and side channels. The plugin baseline is `c3c96d71597aedf065a9d7e78355b733b73a7e97`. Select the native adapter explicitly with `vllm_rlt.core.pd_nixl.InklingNixlScheduler`. The tmpfs reference uses `vllm_rlt.core.pd.InklingPDScheduler`.

## Reproduce

Provision an exclusive Linux H100 SXM/NVSwitch node with matching NVIDIA driver for CUDA 13, CUDA-enabled PyTorch/vLLM wheels, CUDA-aware UCX with its `cuda_ipc` transport, `ucx_info`, and NVIDIA Nsight Systems CLI with CUPTI tracing permission. Use a writable local results volume and a multi-GiB `/dev/shm`. All processes need access to the same private shared directory, IPC namespace, GPUs and pinned checkpoint. Expose HTTP and side-channel ports only on loopback. Store model and build caches before timing. The plugin's optional compiled extension needs a compatible CUDA toolkit and nvcc.

Use Python 3.12 in a dedicated venv. Before provisioning GPUs, run
`python examples/inkling_pd/h100/prepare_wheels.py h100-wheels` on a networked host or copy the staged wheel directory from the experiment. The script verifies each SHA-256 digest. Use `--cached-vllm /path/to/exact.whl` with an existing copy. The public PyPI release endpoint for this vLLM RC returned 404. Its immutable commit wheel was obtained from wheels.vllm.ai. The native core library in that wheel contains sm_90 and sm_90a cubins. Export `WHEELHOUSE` when the wheels live outside the current directory. The wheel directory contains vLLM, the NIXL Python dispatcher, and both ABI backends declared by its published metadata. On H100 this environment selects the CUDA 13 backend. Other Python dependencies, the NVIDIA driver, Nsight and UCX tooling need to be present or installable on the destination.
 The script installs vLLM 0.35.0rc0, the CUDA 13 NIXL 1.5.2 package and this checkout. The vLLM source pin is `6b013f57739fd3d7d3d009921b5391b27825cc49`. The model revision used on 3080 was `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`. Verify the H100 weights against that revision. From the repository root, with a separate fresh output directory for each command:

```bash
export MODEL_DIR=/models/Inkling-2-Mini-VarLoop
bash examples/inkling_pd/h100/init.sh
python examples/inkling_pd/h100/run.py two results-two
python examples/inkling_pd/h100/run.py four results-four
```

`two` runs A then B. `four` runs C, three diagnostic route runs and the D matrix. Use `A`, `B`, `C` or `D` in place of `two` to repeat a single phase. Use `HTTP_BASE_PORT` to change the default port 19120. The second instance uses the next port and NIXL side channels use HTTP port + 100. The harness records the GPU inventory, peer matrix, package versions, revision, model config, launch settings and logs. The default common physical KV layout for the model arms is LBNHC. Set `VLLM_KV_CACHE_LAYOUT=LBHNC` for a separate matched experiment if supported by the selected kernels. Record both runs.

| Phase | Execution | Required evidence |
|---|---|---|
| A | Two independent processes, device 0 exposed by P, native UCX READ on device 1. Only descriptors and acknowledgements cross the control pipe. | NVLink topology and bidirectional peer access. Device registration, selected UCX backend, exact payload on each repetition, native telemetry and wall latency. 4 KiB through 32 MiB, two warmups and ten measured reads per size. |
| B | P(TP1) and D(TP1), C1 and C8. | No intra-TP collective. Readback of all 96 destination states before the first D forward. Reference and source snapshots at final CODA. Full FP32 views of BF16-path logits, fixed history, natural greedy output. |
| C | P(TP2) on GPUs 0/1, D(TP2) on 2/3. | Repeat B on each rank, including a 513-token prompt with a 512-token budget. Require identical P/D pages per rank. Verify generation rejection, cancellation, timeout, reuse and return to idle. Verify nonzero device-transfer telemetry for native runs. |
| D | Two colocated TP2 instances, colocated TP4, 2+2 tmpfs, 2+2 NIXL. | Same seeds, arrival schedule and physical cache layout. Three repetitions per cell, warmup first, no profiler or snapshot hooks. Collect raw request/token timings and transfer measurements. |

In B/C, a late-ack test holds rank zero's genuine completion after a READ. The client closes the HTTP connection or waits for the scheduler timeout. The harness then releases the acknowledgement, checks idle counters and page reclamation. A second fault submits an obsolete native registration generation. A lost process or CUDA/NCCL failure while DMA remains active needs its own disposable-engine test. The configured drain deadline is a fail-stop boundary. Confirm the engine exits, its processes are gone, the survivor's leases expire, a fresh pair can serve, and no stale ticket is accepted. Record this separately from the bounded late-ack test.

## Communication-path acceptance

1. On A, check the reported peer matrix, CUPTI IPC import calls, UCX protocol/lane selection and NVLink traffic during the isolated READ. `wire.log` includes sizes, selected backend, payload checks and native timings. `wire.evidence.json` extracts HtoD, DtoH, DtoD and PtoP activity plus IPC APIs when exposed by the installed Nsight version. Direct access can also use GPU kernels. NVLink counters may require DCGM on some driver versions. Capture DCGM profiling fields 1011/1012 for the selected device pair when `nvidia-smi nvlink -gt d` is unavailable. Record an idle control, sampling interval and counter units.
2. On C, compare the three snapshot-free profiled runs under `route-dual`, `route-tmpfs` and `route-nixl`. Use per-process UCX logs and Nsight traces to identify the P/D copy or kernel. Attribute intra-engine NCCL traffic using the separate NCCL logs and rank/GPU identities. Per-GPU totals with both TP and PD active cannot identify the payload's path on their own. Keep the corresponding reports, IPC import events and timing interval. Do not sum payload readback from the separate correctness runs into CPU staging.
3. If path counters, CUPTI events or UCX lane information are missing, record the relevant item as **unverified**. Successful generation, enabling CUDA IPC, and a UCX backend name are insufficient to certify NVLink or zero host staging. If an engine rejects a cache layout or kernel block split, preserve the logs and physical view geometry. Do not silently change backend to complete the run.

## Performance interpretation

Each arm runs 128/128, 4096/128, 1024/512, and a deterministic mixture of those shapes. The arrival settings are C1 closed loop, C4 at 1 request/s, C8 at 4 requests/s, and a C8 burst. Nonzero rates use seeded exponential interarrival times with bounded client concurrency. Inspect `client_queue_s` when arrivals exceed the cap. TTFT measures the first P token. The first ITL includes the trip to D. Each JSONL row retains the raw responses, per-token intervals, output tokens/s, median and p95 TTFT, TPOT and ITL. GPU utilization samples are timestamped. Report successful sample counts for every cell, errors and cold-cache effects.

Native telemetry records actual bytes, post time, transfer duration and descriptor counts. Per-handle effective bandwidth uses bytes/duration. Sum over ranks only with an explicit label. A tmpfs sample is a timed rank-local export or import of logical payload. A single handoff accounts for both legs. File size includes serialization headers. Native transfers include physical page padding. These quantities and end-to-end latency answer different questions. If native per-cell telemetry is delayed, reconcile log timestamps with the whole-arm `native-telemetry.json` and record an unattributed interval. Keep profiler runs separate from reported throughput.

CPU reproduction of descriptor address calculations is available with `python examples/inkling_pd/h100/cpu_descriptors.py /path/to/vllm-at-pin /path/to/checkpoint/config.json --geometry /path/to/geometry.json`. It uses the pinned vLLM test recording agent and CPU tensors. See [the handoff design](docs/INKLING-NIXL.md) for ownership and scope.

### Portable image

The optional offline Dockerfile takes a CUDA 13 development image that already has the pinned vLLM wheel, a CPython 3.12 environment and nvcc. Create its build context with this commit under `src/`, a Linux `uv` binary, the three NIXL wheels and the `wheel` build-tool wheel. Set `BASE_IMAGE` and `RLT_SOURCE_COMMIT` build arguments. Compilation targets sm_90 and requires no visible GPU. The qualification image does not supply the NVIDIA host driver. Make the Nsight Systems CLI and its target libraries available to the container; use an IPC namespace and CUPTI permissions appropriate for the isolated node. The NIXL wheel carries a private UCX runtime. The Phase A log records the loaded libraries. A separate system `ucx_info` can describe a different build.

The optional `nsight-systems.deb` in the build context installs the checked Nsight Systems 2026.5.2 CLI. The Dockerfile verifies the vendor SHA-256 before extraction. [Pinned Nsight Systems package](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-systems-2026.5.2_2026.5.2.323-1_amd64.deb)

## Hybrid-layout fix on the existing two-H100 volume

Use the volume's `/workspace/environments/h100-venv`, installed SM90 extension,
checkpoint and Nsight. Extract the candidate into a new private directory and
run `examples/inkling_pd/h100/run-volume.sh GATE OUTPUT` from it. The wrapper
checks the active Python source and reuses the installed binary in an isolated
overlay. Use an unused port pair and a fresh output directory per gate.

| Gate argument | Evidence to review before continuing |
| --- | --- |
| `init` | Both HTTP services ready, all 96 views validated, native region/group maps for each peer, device registration and staging status. No client generation. |
| `short` | Only a 32-token prompt. Compare all state, five full logits and natural tokens. Inspect the real page-ID pairs and SHA-256 of every byte outside destination pages before READ and before the first D forward. This gate uses a 2 GiB diagnostic cache per worker and copies non-target bytes to CPU for hashing. Review decoder native statistics, UCX protocol, Nsight and NVLink counter deltas together. Distinguish the diagnostic readbacks from the READ payload. |
| `chunk` | Same C1 state, logits and token comparisons with a 513-token prompt and a 512-token chunk limit. |
| `life` | C1/C4/C8 natural tokens versus the colocated reference, expiration, stale registration, in-flight cancellation and timeout, active decode cancellation, idle KV and subsequent requests. Keep divergent outputs. |
| `perf-two` | Start only after qualifying gates 1–4, including model transfer route review. Three unprofiled rounds, single and dual colocated TP1 controls and tmpfs/NIXL TP1+TP1, identical seeded workload per arm. |

The first-P-token to first-D-token interval includes client handoff and first
decode. Native READ time, bytes and descriptor counts come from connector
telemetry. Per-request physical page-list lengths include any source placeholders.
Tmpfs records export and import separately and counts the import once for
payload volume and timing. vmstat reports whole-host CPU utilization. Inspect failed
gate logs before starting a later gate. The supplied H100 Phase A evidence
applies to its earlier microbenchmark.
