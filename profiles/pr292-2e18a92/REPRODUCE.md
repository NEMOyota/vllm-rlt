# Reproduce the TP2 comparisons

Run the commands from the directory containing this document. Use a clone of the evidence branch to keep the raw traces and archives available. The [manifest](versions.json) pins the reviewed code and each measured H100 version. The [matrix](h100/matrix.json) records the original order, input hashes and launch groups. The PR branch contains no benchmark artifacts.

## Check the archive on CPU

Use Python 3.12, requests, GNU tar, sha256sum and Bash. Pillow with DejaVu Sans is needed for plots. The first command reads only the tables. The second also verifies archive checksums, recomputes HTTP metrics, rebuilds paired summaries, checks output IDs and reproduces the 513-token audit. It writes temporary results outside the checkout.

```bash
python -B tests/verify.py
bash tests/recheck.sh
```

For each job, `formal-1` through `formal-3` contain request records, token IDs, monotonic HTTP times and drain counters. Startup, warmup and all diagnostics are separate. `h100/readback/reports/full/windows.csv` contains route controls too. Filter `test=formal` first, then `grid=main` or `grid=miss`. Pair by service order, workload, trial number and request index. Compare three-window medians per service. Report both orders separately. The elapsed-time denominator of each HTTP window runs from the first request start to the last response end. Grouped events keep their observed time. Their requests do not contribute ITL.

I replaced device UUIDs and private network addresses with stable labels in public machine logs. The publication archives include new checksums and omit the volume copy helper. The raw formal request records, token IDs, measured times and Kineto traces are unchanged.

## Rebuild the profile comparison

The [traces](traces/out) contain the two raw ops-only PyTorch profiles per job plus engine and worker clocks. Capture starts after warmup and a counter-only request. The engine's first scheduling event sets zero and its first sample commit separates prefill from decode. The reducer clips the union of kernel and transfer intervals to the selected phase. It draws both runs on the same time axis.

```bash
scratch=$(mktemp -d)
python -B tests/kit/trace_batch.py traces/out "$scratch/profiles" \
  c1-A:c1-C c1-B:c1-C c1-C:c1-X c1-A:c1-X long-C:long-X
for f in h100/readback/reports/profiles/*.csv; do
  cmp "$f" "$scratch/profiles/$(basename "$f")"
done
python -B tests/kit/collective_timing.py traces/out "$scratch/collectives"
```

## Repeat the GPU comparisons

Use a dedicated Linux host with two H100 SXMs, an idle port 18829, Python 3.12, requests, `vllm==0.35.0rc0` at `6b013f57739fd3d7d3d009921b5391b27825cc49`, PyTorch 2.14.0+cu130, CUDA 13.0 and NCCL 2.30.7. The recorded driver was 595.112.07. Use the Inkling-2 Mini VarLoop snapshot with the config and tokenizer hashes in [environment.json](h100/environment.json). The expected local model location is `/opt/rlt-runtime/models/inkling-mini-varloop`. Mount the snapshot there or change only the model location in a scratch copy of [settings.json](tests/kit/settings.json). Model weights are not included.

Set `RLT_REPO` to a clone containing the four commits in #292. The helper exports `vllm_rlt/` and `pyproject.toml` from each pinned commit, checks the exact source digest from the run, and uses an empty output directory for each service. J uses reviewed head `2e18a92`. The GPU run used `92fe795` and the source digest is identical. Run without `--run` to verify snapshots and construct the commands on CPU. Add `--run` only on an idle, isolated TP2 host. The benchmark uses the local dev RPC endpoint for resource snapshots outside formal windows.

```bash
git -C "$RLT_REPO" fetch https://github.com/InferMatrixLab/vllm-rlt.git refs/pull/292/head
scratch=$(mktemp -d)
python -B tests/replay.py "$RLT_REPO" "$scratch/check" A1 C1 C2 A2 gap-C1 gap-J1 gap-J2 gap-C2
python -B tests/replay.py "$RLT_REPO" "$scratch/regular" A1 C1 C2 A2 --run
python -B tests/replay.py "$RLT_REPO" "$scratch/miss" gap-C1 gap-J1 gap-J2 gap-C2 --run
python -B tests/replay.py "$RLT_REPO" "$scratch/route" gap-check-C gap-check-J --run
python -B tests/replay.py "$RLT_REPO" "$scratch/ops" c1-A c1-C --run
python -B tests/kit/requests_audit.py "$scratch/regular" "$scratch/regular-http"
python -B tests/kit/requests_audit.py "$scratch/miss" "$scratch/miss-http"
```

The regular replay command selects the A/C subset of the original A B C X X C B A run. B and X are historical controls, excluded from the PR and the public launcher. The C/J command reproduces the full reduced-inventory design. It keeps FULL sizes at 1, 2 and 4 for both versions. The [recorded service commands](h100/launches.json) include flags and environment settings. [work.json](tests/kit/work.json) and [extras.json](tests/kit/extras.json) contain the frozen prompt IDs.

## Check the reviewed code

From a clean checkout of `2e18a92` with the repository's CPU dependencies installed, run the following. The [validation log](cpu/validation.log) includes the full CPU result, type checks and formatting. The [review map](REVIEW.md) links the targeted checks to the implementation.

```bash
export CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS=""
git diff --check 1cc7895..HEAD
python .github/scripts/check_doc_links.py
pre-commit run --all-files --verbose
```
