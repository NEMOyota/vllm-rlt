# Checking the #261 data

## Offline checks

Run these commands in this directory on Linux with Python 3.11 or later. The checker only uses the standard library.

```bash
sha256sum -c SHA256SUMS
python verify.py
```

[Expected output](checks/recalculation.txt) includes 833 token sequence comparisons and 300 sampled logits hashes. It also checks the 63 timed windows against the compressed request logs, recomputes the three-round medians and output differences, locates the W4 JIT event and counts five-row replays. The [file manifest](files.csv) gives source and public digests for imported records. The public copy masks machine-specific paths, internal addresses and host IDs, and normalizes log formatting. Numeric performance CSVs retain their original bytes. Gzip on the JSONL files is lossless. The original H100 formal tar has SHA-256 `bff272822ed85db66b28bb90ba43076b16fff5face6141a062bc5892e8c5120d`.

The [host scan](checks/scan_host.py) read the expanded experiment archive, including diagnostic logs and decompressed traces. That larger archive is separate from this review package. The shutdown script used `find /dev/shm -maxdepth 1 -type f | wc -l`. Only the count survived. To check ownership on the next run, record a listing before startup, while P and D are live and after shutdown. Pair inode, owner, size and timestamp with open descriptors or mappings in the engine and tracker processes. Do not unlink objects on a shared host.

## Standalone CPU checks

The PR head is `61413135f02fe2582531d206de0d5a6dc33f8d24`. Follow the [CPU workflow](https://github.com/NEMOyota/vllm-rlt/blob/61413135f02fe2582531d206de0d5a6dc33f8d24/.github/workflows/cpu-tests.yml) with the [pinned vLLM source](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49). Run from the RLT checkout with `VLLM_SRC` pointing at the vLLM source root and `EVIDENCE` pointing at this directory. The CPU environment used Python 3.12, torch 2.14.0+cpu, torchvision 0.29.2+cpu, mypy 1.20.2, Ruff 0.13.2 and clang-format 23.1.3. I used `rpds-py==2026.9.1` for the successful mypy control.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 VLLM_PLUGINS="" VLLM_TARGET_DEVICE=cpu
export PYTHONPATH="$PWD:$VLLM_SRC" MYPYPATH="$VLLM_SRC"
python -m ruff check .
python -m ruff format --check .
git ls-files -z -- 'csrc/*.cpp' 'csrc/*.h' 'csrc/*.cu' | xargs -0 clang-format --dry-run --Werror
python -m mypy
python .github/scripts/check_doc_links.py
for script in examples/*.sh benchmarks/run-serving.sh
do
  bash -n "$script"
done
python "$EVIDENCE/checks/doc_cli.py"
python -m pytest -q tests/plugin/test_pd*.py
python -m pytest -q tests/plugin/test_cuda_graph*.py tests/plugin/test_scheduler*.py
python -m pytest -q
python -m pytest -q -c pyproject.toml "$EVIDENCE/checks/test_page_sweep.py" "$EVIDENCE/checks/test_pressure_sweep.py"
python -m pytest -q -s -c pyproject.toml "$EVIDENCE/checks/test_pause_import.py"
```

The CLI check stops before creating services. Optional codec, compiled GPU extension and NIXL warnings are retained. For the scheduler control, use a separate checkout of `6c805fa0b3c9f1ff7ebe5f00ca814024eb40829a`, overlay only `tests/plugin/test_pd_nixl.py` from the PR head and set `PYTHONPATH` to that checkout first. Run the pause reproducer above and the following selection on each tree.

```bash
python -m pytest -q --tb=short tests/plugin/test_pd_nixl.py \
  -k 'pause_drains_import_through_first_install_only or export_reclaims_sliding_window_before_send_completion or native_load_limits'
```

With `rpds-py==2026.12.2` mypy rejects the type parameter syntax at line 53 in the installed stub under the repository's Python 3.11 target. I reproduced that on the [unchanged base](checks/rpds-main-new.log) and the [PR](checks/rpds-repo-new.log). With `2026.9.1`, the [base](checks/rpds-main-compatible.log) and [PR](checks/mypy.log) pass. [Exit codes](checks/exit-codes.json) include these expected negative controls as well as the pre-fix scheduler runs.

## GPU measurement contract

[The merge parents and trees](build/heads.txt), [commit stack](build/stack.txt) and [selection](h100/summary/verification.json) separate the standalone PR from the integrated H100 measurement.

- **RTX 3080.** `fwd-base` is standalone and `fwd-jit` is the integration. Each has 74 windows including 36 timed ones. Pair the same plan ID and request across builds, including the producer's first token and the consumer's remaining IDs. Compare sampled tensors by window, role and rank. [Standalone settings](rtx3080/fwd-base/run.json) and [integration settings](rtx3080/fwd-jit/run.json) identify the host fixture and TP2 per role.
- **H100.** [Hardware and packages](h100/environment.json) · [topology](h100/topology.txt) · [checkpoint dtypes](h100/checkpoint.json) · [launch configuration](h100/launches.json) · [effective F settings](h100/raw/F/effective.json). The launch record preserves the historical external worker extension and placeholders for machine-specific values. For the current standalone commands use the [serving guide](https://github.com/NEMOyota/vllm-rlt/blob/61413135f02fe2582531d206de0d5a6dc33f8d24/docs/inkling-pd.md).
- **Requests.** [Plan](h100/plan.csv) lists scheduled order and prompt hashes. The [input ledger](h100/community-inputs.json) gives lengths and checksums. The [timed ledger](h100/summary/windows.csv) records execution. All three deployments shared the workload plan and global concurrency. W6 and W7 use the same frozen 64 public ShareGPT prompts, EOS allowed, capped at 512. W1–W5 use fixed output lengths. Each timed window followed eight excluded warmup requests. Each deployment used one service start with rotated order across three rounds.
- **Statistics.** Measure from client dispatch to the last completion. Keep all requests for throughput. Use the median of each window metric across three repetitions. Divide F by S for throughput and S by F for latency. Count throughput plus TTFT and TPOT p50/p95 at 95% per case. ITL excludes streams with multiple tokens in an event. [Coverage](h100/independent/paired-itl.csv) is reported separately. The router yields T0 after P returns, before it submits to D.
- **Streams.** The formal records for [native PD](h100/raw/S/formal.jsonl.gz), [RLT PD](h100/raw/F/formal.jsonl.gz) and [two replicas](h100/raw/H/formal.jsonl.gz) include output IDs and event timestamps. In the replica logs P and D are just the two process labels. Paired self-comparisons use all three combinations of rounds. Cross-build comparisons use equal round and request index. A stable difference requires both sides to repeat their own output exactly three times.
- **Diagnostics.** Profiling, cancellation, W5 connection checks and logits replay ran separately. [Per-phase timings](h100/figures/phase-deltas.csv) overlap, so do not add host polling time to the READ span. In the [cohort file](h100/cohort/cohort.csv), A/G refers to native/RLT local execution and S/F to native/RLT PD. These are historical divergence probes, separate from the seven timed workloads.

This package supports offline verification of the recorded measurements. Rebuilding the temporary integration, the trusted router, the device services and the complete frozen input corpus requires the original experiment kit. The standalone H100 comparison remains pending.
