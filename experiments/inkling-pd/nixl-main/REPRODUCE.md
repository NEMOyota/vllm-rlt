# Reproduce the Inkling 1P1D review

[Results](README.md) · [Thread map](261-REVIEW.md) · [Failure analysis](DIAGNOSTICS.md) · [Full command lines and effective settings](launches.json)

Start with two **separate** checkouts. The evidence branch preserves a historical repository snapshot. Point `PR` at the code checkout, never at that snapshot. Use Linux, Bash, GNU coreutils, Python 3.12, an unshallowed Git history and fresh output directories. All scripts below run locally. None provisions hardware or changes a GitHub ref.

```bash
export PR=/path/to/code
export EV=/path/to/evidence/experiments/inkling-pd/nixl-main
export JOB="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
test "$(git -C "$PR" rev-parse HEAD)" = df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba
git -C "$PR" merge-base --is-ancestor 22e334ebfae753d77e1c81b03bc8cc7e4c4234ca HEAD
(cd "$EV" && sha256sum --quiet -c SHA256SUMS)
python3 -B "$EV/diagnostics/verify.py"
python3 -B "$EV/diagnostics/compare_mypy.py" "$PR"
```

The checksum and `verify.py` steps can run from the evidence directory alone. The latter checks 280 measured windows against 16,190 requests, recomputes medians and pass counts, checks the failed W5 record, state hashes, cancellation order and 83 output contrasts, then compares the result with [correctness.json](correctness.json). Add `--emit` to print a fresh summary. [plot.py](diagnostics/plot.py) redraws the two overview charts from these CSVs with Pillow and DejaVu Sans. Run it in a disposable copy to preserve the checked files.

## CPU and documentation gates

Use a fresh virtual environment and the dependency versions in the [CI workflow](https://github.com/InferMatrixLab/vllm-rlt/blob/22e334ebfae753d77e1c81b03bc8cc7e4c4234ca/.github/workflows/cpu-tests.yml#L25-L57). The following mirrors its empty-device vLLM setup. The HTTP controls also use HTTPX and Uvicorn. An already provisioned environment can skip installation.

```bash
export VLLM_SOURCE=/path/to/vllm
test "$(git -C "$VLLM_SOURCE" rev-parse HEAD)" = 6b013f57739fd3d7d3d009921b5391b27825cc49
python -m pip install ruff==0.13.2 mypy==1.20.2 clang-format==23.1.3
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 torchvision==0.29.2
python -m pip install -r "$VLLM_SOURCE/requirements/common.txt" pytest triton \
  'setuptools-scm>=8.0' 'setuptools-rust>=1.9.0' httpx==0.29.0 uvicorn==0.56.0 Pillow
(cd "$VLLM_SOURCE" && VLLM_TARGET_DEVICE=empty python setup.py egg_info)
python -m pip install --no-deps -e "$PR"
bash "$EV/diagnostics/recheck.sh" "$PR" "$JOB/ci" ci
```

[CI replay log](checks/recheck.log) · [Package and import check](checks/cpu/verify-imports.log) · [PD test inventory](checks/cpu/coverage.csv) · [Full JUnit report](checks/cpu/full.xml). The 134 PD cases are part of the full suite. The runner checks the documentation workflow and additionally parses every shell script in the PD example. Use `offline` in place of `ci` to run the launcher, negative controls, parser checks, historical plan and evidence audit only. The native argument parser is intercepted after parsing and never serves a model.

## Host-memory READs and HTTP controls

The [host test](diagnostics/test_read_cancel.py) uses the pinned scheduler and a small allocator fixture. The [agent](diagnostics/dram_peer.py) requires Linux with NIXL 1.5.2 and its UCX backend on loopback. No GPU is exposed. If NIXL lives in the same Python environment, leave `PD261_READER` unset. Otherwise set it to an executable wrapper that runs `/path/to/nixl/python -u "$EV/diagnostics/dram_peer.py"` and preserves stdin/stdout. The scheduler and worker bridge exchange JSON over pipes. Only the helper's private source child is suspended, and only while establishing a real in-flight poll. These runs occupy no GPU.

```bash
bash "$EV/diagnostics/recheck.sh" "$PR" "$JOB/dram" host
python -B "$EV/qualification/w5_control.py" "$PR" "$JOB/C8.json" "$EV/checks/w5/w5.json"
python -B "$EV/diagnostics/w5_keepalive.py" > "$JOB/pool.json"
python -B "$EV/diagnostics/bench_keepalive.py" "$PR" > "$JOB/bench.json"
```

Host mode executes the same two cancellations once without the device-test observers and once with them. [Direct log](checks/read/read-cancel-final-direct.json) · [Observer log](checks/read/read-cancel-final.json) · [Independent recheck](checks/read/recheck-host.log). The W5 control uses real HTTP and synthetic responses. Its connection-expiry race depends on host scheduling. Keep the results of every run, including a missed overlap. The archived [failed window](checks/w5/one-F-line24.jsonl.gz) is the original JSONL record. With access to the full producer and consumer logs, use `python -B "$EV/diagnostics/w5_archive.py" /path/to/028sri0m6w8x66-one/parts/F.tgz` to reconstruct [the timeline](checks/w5/w5.json).

## Targeted device checks

Use the reviewed **`df4ce8f`** checkout. These probes passed CPU preparation and negative controls. They still require a real two-H100 run. Use an isolated host with the [recorded packages](raw/records/software.json), [pinned model](checkpoint.json), working NIXL, and both GPUs idle. Keep developer RPCs on loopback. The runner checks the source, weight digests, roles, plugin isolation, GPU occupancy and effective runtime inventories. It stops its own process groups even if a check fails. The original server setup is [here](replay/shared/run.sh#L47-L61).

```bash
python -B "$EV/qualification/qualify.py" dry --source "$PR"
# On the provisioned GPU node, after restoring the runtime and model to SSD
source /opt/rlt-runtime/scripts/bootstrap.sh
py=/opt/rlt-runtime/venv/bin/python
out=/opt/pd261-check-$(date -u +%Y%m%dT%H%M%SZ)
"$py" -B "$EV/qualification/qualify.py" all --source "$PR" --out "$out"
```

Modes `cancel`, `logits` and `w5` also run independently. Supply a fresh `--out` each time. The default checkpoint is `/opt/rlt-runtime/models/inkling-mini-varloop`. Override with `--model` if the verified copy is elsewhere. HTTP uses ports 23950–23951 by default, with NIXL side channels 100 higher. Keep the command's exit status, the entire output directory, `summary.json` and any exception traceback. A completed command means recorded evidence. Exit 1 can mean BLOCKED or a runtime error, and exit 2 indicates a failed check or invalid invocation. Read the status before interpreting any data.

1. **Cancellation** uses a 1,024-block pool, two 3,072-token requests in the same transfer dispatch, then a 4,096-token successor. The scheduler waits for the pair before allocation. The trigger requires an actual `PROC`, followed by scheduler acceptance and another poll starting after acceptance on the same handle. Check `lifecycle/{scheduler,http}-events.json` and the corresponding verdicts. If the IPC window is too short, a separate `cancel --transport tcp` run constrains UCX TCP segments with GPU buffers. Label this as a staging control and inspect UCX logs before identifying the data path. It cannot certify CUDA IPC.
2. **Logits** uses [three fixed samples](qualification/samples.json). Each native/RLT pair runs locally on P and then as PD. The [worker](qualification/hooks.py) records full vectors before forcing the common history, then leaves the disputed output free. [The comparator](qualification/quality.py) rejects row, width, prefix, slot, block-table and input mismatches. The isolated C1 controls cannot reconstruct the concurrent W2/W3 geometry that was never recorded. A missing historical pair stays BLOCKED. To recalculate from saved vectors use `"$py" -B "$EV/qualification/qualify.py" compare --source "$PR" --out "$out"`. Keep `matched.json` alongside the original device output.
3. **W5** runs the 64 archived inputs at C8 with 5 s and 2 s idle expiry, with per-leg HTTP transport events and ASGI entry/exit logs. Retain `F/W5.json`, both arms' pool logs and both service logs. There are no automatic POST retries.

## Original W1–W7 and profiling protocol

This separate path reconstructs the **historical** five-arm campaign. The [range diff](checks/rebase.txt) preserves the relationship between the measured and reviewed builds. Timed and lifecycle kits resolve runtime files from `c246299`. The profile kit uses `df4ce8f`, where control metadata is already fixed. [build.py](replay/build.py) checks each file against its original digest before assembling any kit. Frozen token IDs replace the need to download raw ShareGPT text. The W6/W7 subset is new, with [its own provenance](replay/shared/inputs/ShareGPT-W67-Inkling/provenance.json).

```bash
# CPU-only stages. On the GPU node pick a new path under /opt instead.
stage="$JOB/replay"
python -B "$EV/replay/build.py" --source "$PR" --out "$stage"
(cd "$stage" && python -B -m unittest discover -s post -p 'test_*.py')
bash "$stage/launch/qualified-run.sh" check
```

The wrapper selects only G, A, F, S and H from the original harness. G starts with the controls and two W rounds. A, F, S, H then run the controls and one W round each. H, S, F, A, G finish the remaining rounds. There are 210 W windows, 70 controls and 1,680 W warmup requests. Diagnostics and lifecycle checks follow in separate services. The original sessions include intentional early stops after the shortened plan, a continued diagnostic run and the corrected lifetime run. [Session exits](raw/records/sessions.csv) · [Selected windows](raw/window-index.csv) · [Five verified kits](checks/replay.log)

The historical GPU launcher expects a restored network volume mounted at `/workspace`, its original bootstrap script and the `inkling-h100-v1` release. It checks the manifest digest and restores onto SSD before serving. With those prerequisites present, on the dedicated pair use a unique lower-case label and a new staging directory.

```bash
label=review-261-$(date -u +%Y%m%d%H%M%S)
stage=/opt/$label
python -B "$EV/replay/build.py" --source "$PR" --out "$stage"
bash "$stage/launch/qualified-run.sh" check
bash "$stage/launch/qualified-run.sh" run "$label"
python3 -B "$stage/tools/read_parts.py" /workspace/results "$label" "$stage/import"
bash "$stage/tools/analyse.sh" "$stage/import" "$label" "$stage/report" replay
```

The analysis needs Pillow and the fonts in [art.py](replay/post/art.py). It creates fresh tables, trace reductions and figures. To inspect the original mirror instead, import label `028sri0m6w8x66` with `--archived` and use `archived` as the final analysis argument. The [37-part archive](checks/ALL-RAW.txt) is retained separately. The [file ledger](raw/records/archive-files.csv), [trace inventory](profiles/profile-files.csv), raw CSVs and reduced timelines are here for review without the full binary traces. [collect_records.py](diagnostics/collect_records.py) and [collect_stable.py](diagnostics/collect_stable.py) read the original unpacked tree and its summary directory.
