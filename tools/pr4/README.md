# Study 03 · Reproduction guide

[Results](../../QUALIFICATION.md) · [Independent checks](../../PR4-LOCAL.md) · [Data](../../data/pr4) · [Review the candidate](https://github.com/NEMOyota/vllm-rlt/compare/7a4070d43eb2a33b59989cc3f2e19ed1438bb411...e309a490f697d219b2816109aed00c31d75864a1)

These scripts operate on an existing checkout and, for the GPU run, an already provisioned machine. The scripts do not manage cloud resources. Use Python 3.12, a recent Git version and the vLLM environment in [the runtime table](#runtime). Keep the subdirectories intact.

For the separate W1 and W3 **single-request profiling** follow-up, use the [F/G2 reproduction guide](c1/README.md). It reuses the frozen trees here and needs no ShareGPT corpus.

## 1. Recover the source trees without updating any branch

Run the commands below from this directory in the performance wiki checkout. The separate code checkout must contain the [base revision](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411). The [Git bundle](series.bundle) includes the exact #294 commit and both qualification merges on top of this base. It contains no weights.

| Source | Commit | Git tree |
|---|---|---|
| #294 standalone | `e309a490f697d219b2816109aed00c31d75864a1` | `4cd6cef825f0e1bc2234afc400c94abbc382c7b5` |
| F · #257 + #292 + #293 | `61466c52061654236e3d69a28ad9b72c7e5915a4` | `f3219df19d2109c4540d1becd4df86ac75fd3621` |
| G1 / G2 / G3 · F + #294 | `48cb5a02b7bd1a4e5f4dfe9bd954dc5f844a5573` | `9ac2b63bfcdda5e1fd28b23dd63f326fa93a7b96` |

```bash
set -euo pipefail
ROOT="$PWD"
REPO=/path/to/Plugin2
T=$(mktemp -d)
git -C "$REPO" bundle verify "$ROOT/series.bundle"
python -B materialize.py "$REPO" "$T/dry"
python -B "$T/dry/h100/series.py" --dry-run > "$T/plan.json"
python -B "$T/dry/h100/check.py"
python -B "$T/dry/h100/drymatrix.py"
python -B test_scoring.py
```

The materializer restores two trailing blank lines in the archived launcher before comparing file hashes. The cloud bootstrap is specific to the original host and is omitted. Its entry remains in the original manifest for archive verification.

The dry run uses mock responses or a loopback HTTP endpoint. It checks the 330 planned windows, 21 service configurations and 48 observer scenarios. Scoring tests separately exercise the direction of latency ratios, threshold rounding, incomplete evidence, repeated windows, prompt mismatches and ratio of medians.

## 2. Reproduce the fixed-depth inputs

W1–W5 use the pinned native random dataset loader at seed zero with no length variation. W6 and W7 use the same ordered selection from [ShareGPT V3](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json). The 64 prompts are the first 64 of the 256, with no oversampling. The original community file has a different provenance. This campaign makes a fresh, matched comparison.

The public package omits raw ShareGPT content and generated text. Retrieve the source under its terms. The [provenance file](inputs/ShareGPT-W67-Inkling/provenance.json) pins the exact source, tokenizer, sampler and ordered token hashes. The [builder](materialize.py) samples 264 entries to reconstruct the frozen 256-entry plan and its eight archived warmup entries. The actual benchmark uses the pinned client's eight warmups for each window.

```bash
MODEL=/opt/rlt-runtime/models/inkling-mini-varloop
SOURCE=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json
python -B materialize.py "$REPO" "$T/run" --model "$MODEL" --source "$SOURCE"
python -B "$T/run/inputs/ShareGPT-W67-Inkling/verify.py" --model "$MODEL"
python -B "$T/run/h100/community.py" --check "$MODEL"
```

If the two frozen files are already available, use `--corpus /path/to/ShareGPT-W67-Inkling` in place of `--model ... --source ...` when materializing. In both cases the file hashes must match. The final CLI check compares the real pinned sampler against [input fingerprints](plans/community-inputs.json). The public package includes the exact synthetic C8 and traffic manifests in [compressed JSON](h100/waves.json.gz).

## 3. Execute on an idle two-GPU node

### Runtime

| Setting | Value |
|---|---|
| GPU | 2 × H100 SXM 80 GB, NV18, TP2, driver 595.112.07 |
| Model | Inkling-2 Mini VarLoop, checkpoint `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`, BF16 execution, full three-pass, independent per-pass KV |
| Runtime | vLLM 0.35.0rc0 at [6b013f5](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49), PyTorch 2.14.0, Triton 3.8.0, Transformers 5.24.1, flashinfer-python 0.7.6 |
| Common serving | Async depth 2, Prefill interval 1, chunk 512, 128 active slots, max length 4,608, prefix caching and extensible KV off, 90% memory setting and explicit 3,072 or 1,536 block override |
| Native | Native scheduler, model runner, MP and graph policy. No RLT plugin. |
| F and G | Striped executor selected explicitly, JIT warmup enabled and C+72 graph configuration. F runs without #294. The G settings differ only by policy. |

The [manifest](h100/pins.json) includes source hashes covering the serving client, model, scheduler and worker. Use the same local model path on the test host. A symlink to the local checkpoint at that path is sufficient. Run in a new results directory and avoid `python -O`.

```bash
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TZ=UTC
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset PYTHONPATH PYTHONOPTIMIZE
cd "$T/run"
python -B capture_clock.py start
python -uB h100/series.py --run "$PWD/runs" 2>&1 | tee session.log
python -B capture_clock.py end
python -uB h100/series.py --verify "$PWD/runs" 2>&1 | tee verification.log
```

The full matrix starts thirteen timed services and eight instrumented ones. `h100/series.py --run NEW_DIRECTORY main-A` runs a named subset for debugging. The full verifier rejects an incomplete matrix. Never combine partial results to replace a slow window.

- [Service plan](h100/series.py) and [launch code](h100/runner.py) specify the explicit graph inventory, executor, model and KV controls. [Worker observations](tools/qualified_worker.py) and [scheduler traces](tools/qualified_sched.py) are confined to separate local diagnostic services.
- [Native client](h100/community.py) calls the pinned vLLM benchmark for each W window. [Custom client](h100/measure.py) records client-visible events and token IDs for C8 and fairness. The same request IDs within a trial identify corresponding submissions.
- [Independent verification](h100/audit.py) checks inputs, command lines, outputs, per-rank traces, ownership and releases. A completed protocol can still fail the 95% performance rule.
- [Execution counters](mechanism.py) separate dispatches, physical forwards, real rows and padding. The instrumentation is disabled for the 330 measurements.

## 4. Regenerate tables and the dashboard

For the published CSVs, run these commands from this directory. The optional PNG rendering requires Playwright and Chromium. The offline dashboard runs without a server.

```bash
cd "$ROOT"
python -B aggregate.py
python -B verify_timing.py
python -B output_context.py
python -B dashboard.py --out "$T/charts" --chrome /usr/bin/chromium
```

The offline `output_context.py` command rebuilds [within-service and cross-service counts](../../data/pr4/output-context.csv) using the published tables. It checks the workload, round and request index of every F/G2 mismatch against the original export. The `--runs` form below also rebuilds the [character prefixes](../../data/pr4/output-prefixes.csv) and [same-input concurrency comparison](../../data/pr4/same-input-concurrency.csv) from the original windows without exporting text.

To process raw evidence, point the exporter at the run directory. Use a separate copy of the wiki data tree for comparisons with earlier studies. The runs directory must sit next to the harness and the `metadata` directory containing clock anchors.

```bash
cp -r ../../data "$T/review-data"
python -B export_observations.py "$T/run/runs" "$T/review-data/pr4"
python -B mechanism.py "$T/run/runs" "$T/review-data/pr4"
python -B queue_detail.py "$T/run/runs" "$T/review-data/pr4"
python -B repeatability.py "$T/run/runs" "$T/review-data/pr4"
python -B align_output.py "$T/run/runs" "$T/review-data/pr4"
python -B output_context.py "$T/review-data/pr4" --runs "$T/run/runs"
python -B profile_summary.py "$T/run/runs" "$T/review-data/pr4"
python -B aggregate.py "$T/review-data/pr4"
python -B verify_timing.py "$T/review-data/pr4"
python -B dashboard.py --data "$T/review-data/pr4" --out "$T/review-charts"
```

For a trusted local copy of the original campaign archive, `python -B offline_check.py EXTRACTED_ROOT` reconstructs the original absolute path to the audited ShareGPT file after checking its bytes. The hardware run checked the original arguments directly. The offline helper keeps the archived evidence unchanged.

## 5. Reproduce the independent scheduler controls

Use the Plugin2 test environment with the pinned vLLM on the import path. For each revision, run in a clean checkout. The real scheduler receives deterministic synthetic sampling receipts. The test fixture does not model GPU time.

```bash
git -C "$REPO" worktree add --detach "$T/pr4" e309a490f697d219b2816109aed00c31d75864a1
cd "$T/pr4"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/plugin/test_first_decode_lookahead.py tests/plugin/test_prefill_sharing.py
python -B "$ROOT/tools/replay.py" "$T/trace-pr4" pr4
python -B "$ROOT/tools/progress_cpu.py" "$T/progress-pr4"
python -B "$ROOT/tools/order_probe.py" "$T/progress-pr4/sustained.csv" "$T/order-ablation.csv"
cmp "$T/order-ablation.csv" "$ROOT/../../data/pr4/local/order-ablation.csv"
```

The separate code checkout needs the relevant commit objects. If missing, import the bundle with `git -C "$REPO" bundle unbundle "$ROOT/series.bundle"`. Use `base` as the last replay argument on upstream and `stack` on the combined tree. Placements and CPU outcomes are reported in [the independent checks](../../PR4-LOCAL.md).
