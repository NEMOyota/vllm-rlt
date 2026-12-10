# PR 257 final qualification

Freeze the plugin at `8388958292cc0fad05e630ef9bfb8dc3550108a2`. The public PR head is `74cbb736`. Its parent-side control for default behavior is `704326a1`. The eligibility change affects model-state qualification and its regression test. The 3080 Phase B (52/56 at 75313cc) and H100 TP2 (6/6 at 8388958) are historical evidence.

The [final report](FINAL-CORRECTNESS-REPORT.md), [assertion matrix](QUALIFICATION-MATRIX.csv) and [review blockers](PR257-REVIEW-READINESS.md) record the executed cases. Use the [archive inventory](ARCHIVE.md) to locate the per-attempt logs, tensors and checksums.

## Execution plan

|ID|Placement|Experiment and required evidence|
|---|---|---|
|01|3080 smoke, H100 TP4|Reuse the six TP2 arms U/D/A/B/C/async and C/sync. Add B/sync for the matched comparison. Match each rank to its reference, physical rows, tokens and owner pages. Exercise 3/5/6/7, growth and shrink. Require full KV, Conv, hidden state, logits, replay and untouched canaries.|
|02|3080 TP2 then TP4|Use identical B/C requests and one individually serviceable calibration request. Freeze the small pool only after an allocation-driven victim is observed. Compare tight and roomy pools in sync/unchunked and async/chunked. Require the victim's committed history and a later padded replay, slot/page and drain evidence.|
|03|3080 TP2, TP4|Replay the archived forced case at temperature .85 on TP2, forced 0/.85 and simultaneous cancellation/replacement on TP4. Compare free-running output, feature OFF, and matched histories/layouts. Keep the four historical outcomes.|
|04|3080 TP2|Use the isolated worker extension and external supervisor in the pinned TP2 kit. Prove matching submitted graph and active peer NCCL kernel before injecting the required-binding failure. Record bounded worker exit, cleanup and clean restart.|
|05|3080 smoke, H100 TP2|Use the calibrated capacity from 02. Observe async preemption and cancellation during an actual 5→8 submission, pending receipt, reclamation, reuse and subsequent decode.|
|06|CPU, 3080|Run actual model-layout eligibility and fail-closed cases. Check single-card references, default vs U, partial depth, runtime speculation and supported prefix caching with real cache hits and reuse.|
|07|CPU|Run full pytest, Gloo 2/4, positive and reverted eligibility controls, Ruff, Mypy, clang-format, documentation links and example syntax. Inspect upstream applicability separately.|

The historical tool revision is `ddd9603bf4237c38d3086e5b0942ce02325402d4`, directory `experiments/h100-tp2-qualification`. Use `git archive` against this commit for its Python modules. The [3080 archive](https://github.com/NEMOyota/vllm-rlt/tree/ae8a2040e9ef27668c54003eda5dc3d5fc419c5a/experiments/rtx3080-phase-b) supplies the original experiment data and Gloo control. Preserve dated attempt directories including failures.

## Source review

* RLT #222 shares ordinary graph captures and checks output at different depths. #255 adds masked KV backfill for Ouro and exercises fallback. Their numerical controls motivate full-depth, short-depth and dummy-page comparisons on Inkling.
* RLT #243 reproduces allocation failure with individually serviceable requests; explicit full depth must remain replayable. #254 separates KV admission, scheduling and in-flight completion. An end-of-run free counter alone cannot establish safe reclaim.
* Native vLLM #26385 refreshes all token IDs after preemption. #28787 preserves the complete history across asynchronous chunked prefill. Save the victim's IDs at the point of preemption and compare after replay.
* Native #72294 coordinates DP/PCP redispatch. TP here uses startup inventory agreement and required-replay fail-stop. Rank-local fallback can enter different collectives; a Gloo exception alone does not exercise that failure.
* The prefix-cache condition in model_runner.py governs a tail-MoE optimization; the TP eligibility predicate itself does not exclude prefix caching. Prefix-hit coverage requires a real run.

Full qualification requires the assertions in every row. A successful request, process exit, historical pass, or untriggered diagnostic does not establish case acceptance.

## Reproduce

Materialize the historical kit from the fork before working offline. The following commands create new directories.

```bash
git fetch --no-tags origin ddd9603bf4237c38d3086e5b0942ce02325402d4
git fetch --no-tags origin 8388958292cc0fad05e630ef9bfb8dc3550108a2
git fetch --no-tags origin 704326a12f8a5ca5fc2cd3bdcbd04456931534d5
here=experiments/pr257-final
bash "$here/prepare-kit.sh" /opt/rlt-runtime/final-qualification-kit
python "$here/h100.py" EXP01 --kit /opt/rlt-runtime/final-qualification-kit \
  --gpus 0,1,2,3 --out /workspace/results/pr257-final/EXP01 --dry-run
```

On a restored H100, the local SSD source, model and extension hashes must match the candidate. Remove `--dry-run` to execute. EXP04 uses two devices and its own isolated service; EXP06 uses a two-device preflight before running the TP1 services on the first device. EXP05 takes `--blocks` and `--calibration` pointing to EXP02's successful 3080 calibration. It compares B and C, records natural-victim events, five-row cancellation and late receipt ordering. Review per-pass state, reuse and reference evidence before signing off the whole lifecycle gate.

For the 3080 host, `prepare-rtx.sh NEW_DIRECTORY` exports candidate/base and the historic clients. `nemo-stage.sh DIRECTORY 2 history` reserves only the plugin pair; `2 calibration` reserves the native pair. The site-specific wrapper knows the original two services and restores the original public endpoints. Run the compatibility stage and an isolated TP2 fail-stop after the numerical stages. For TP4, the accepted tight configuration is 168 blocks (4-token Short Conv pages) versus 100 blocks on TP2 (8-token pages). Both use eight 8/88 requests. A dropped connection should be followed by checking reservation logs and both original endpoints. The image must contain the pinned SM86 runtime. Diagnostic CUDA-GDB attaches only inside the experiment container's private PID namespace. Each attempt retains engine logs and request data; a client exit code alone is insufficient for acceptance.

## Interpreting artifacts

`client-status.json` and the reservation's `cases.exit` record completion, not a pass on numerical or lifecycle assertions. Run `case_summary.py ATTEMPT/data` in the pinned Python environment. The historical strict comparison is indexed by the acceptance array's 1-based ordinal. BF16/FP32 comparisons use the historical exact-value criterion at matched geometry. Forced responses are not independent free-generation comparisons; inspect the recorded natural sampler choices. EXP04 requires the active NCCL proof, worker exit, memory release and restart. EXP05 requires both observed race ordering and independent correctness evidence.

Pinned CI is reproduced with `cpu-ci.sh` in a detached worktree. The CUDA wheel inside the SM86 image cannot infer a device in a CPU-only container for six configuration tests. The CI-equivalent suite uses the pinned vLLM sources and CPU PyTorch wheel. The CPU-only image remains useful for Gloo and for the eligibility mutation.

For site-specific RTX execution, freeze a fresh run root with prepare-rtx.sh. The reservation script checks the real services for outstanding requests, locks the selected devices, and validates the original endpoints after restoring them. The short-calibration stage runs the TP2 tight/roomy matrix. The tp4-final stage independently calibrates TP4 after the irregular-width smoke, historical controls and isolated executor failure. The prefix-control stage covers short/mixed depth, matched prefix and the second asynchronous reuse probe. The tp1 stage runs four single-card references in graph and eager modes. Do not overlap reservations on the same GPUs.

Use paired_results.py with the raw root and TP degree for comparisons. The selected paths identify the latest completed attempts; interrupted and earlier attempts remain individually listed by export_results.py. first_recovery.py locates the first sampled differing field alongside the first preceding difference in the physical execution trajectory. It cannot identify an unobserved causal operator.

To resume a single unfinished RTX attempt in isolation, use the same reservation wrapper, e.g. `bash tools/nemo-stage.sh "$root" 2 single natural C --sync --blocks 100 --prompt-length 8 --output-length 88 --live 8`. This creates a fresh attempt ID. The comparative analysis lists the exact attempt selected for each arm.

Per-attempt BLOCKED can indicate that the raw single service alone cannot satisfy a paired assertion. The top-level matrix records independent matched checks. File-level tensor comparisons require identical shape, dtype and bytes, including signed zeros, of the archived arrays. Model hooks materialize selected GPU tensors as FP32; such comparisons cover those snapshots. Unreferenced-page canaries hash the actual byte view. The separate cross-degree logit study uses its preregistered floating-point threshold.

Use archive.sh after restoring services to build a compact digest-indexed bundle on nemo-server. Raw tensors, engine streams and failed attempts remain in the recorded RTX root. The compact archive carries SHA-256 manifests for the original files and its own checksums.

The first 168-block TP4 synchronous plan gave no evictions. Reproduce the independently calibrated supplement with `bash tools/nemo-stage.sh "$root" 4 tp4-sync-pressure`. The 138-block 8/64 probe also admitted all requests without an eviction. The free 4/44 plan at 100 blocks produced a real committed victim and subsequent required stages. Pair the supplementary runs with `python tools/paired_results.py "$root" 4 sync-pressure`.
