# Reproduce the #294 single-request comparison

[Plots and findings](../../../PR4-PROFILING.md) · [Data and trace excerpts](../../../data/pr4/c1/README.md) · [Parent harness](../README.md)

## Regenerate the five charts without GPUs

Check out the performance branch at the commit linked in the PR and run the following from `tools/pr4/c1`. Python, NumPy and Matplotlib are sufficient for the plots. The figures use the unprofiled client data and the two-rank ops-only timelines.

```bash
set -euo pipefail
HERE=$PWD
T=$(mktemp -d)
python3 -B draw.py ../../../data/pr4/c1 "$T/plots"
ls -lh "$T/plots"
```

## Frozen inputs

| Component | Identity |
|---|---|
| Native vLLM | `6b013f57739fd3d7d3d009921b5391b27825cc49` |
| Inkling-2 Mini VarLoop | `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2` |
| F · #257 + #292 + #293 | `61466c52061654236e3d69a28ad9b72c7e5915a4` |
| G2 · F with #294 running-first and lookahead | `48cb5a02b7bd1a4e5f4dfe9bd954dc5f844a5573` |
| Standalone #294 in G2 | [e309a49](https://github.com/NEMOyota/vllm-rlt/commit/e309a490f697d219b2816109aed00c31d75864a1) |

The [original study](../README.md#1-recover-the-source-trees-without-updating-any-branch) provides the source bundle and base commit. Use an existing Git clone of Plugin2 with the base object `7a4070d43eb2a33b59989cc3f2e19ed1438bb411` available. The checkout can stay on its current branch. The materializer creates a new directory and restores the recorded files there.

## Verify the harness offline

Use the same directory and variables as above. The client needs Python with `requests`. The [preparation script](prepare.sh) restores the measured runner and checks [139 SHA-256 entries](MEASURED-SHA256SUMS) before running the C1 dry run. It compares the two service commands to the main study with the interpreter path and chosen port normalized.

```bash
REPO=/path/to/existing/vllm-rlt
bash prepare.sh "$REPO" "$T/kit"
```

This supplement uses only synthetic W1 and W3 workloads. The parent materializer prints a general ShareGPT warning when W6 and W7 are missing. They are outside the C1 runner's plan. The pinned dataset loader generates eight prompts per shape at seed 0. The historical text and token ID hashes must match. Both shapes request 128 tokens at temperature zero with EOS ignored and prefix caching disabled.

## Execute on two idle H100s

Use the [pinned runtime and model](../README.md#runtime). The measured host had two H100 80 GB HBM3 GPUs with an NV18 link. Reserve space for profiler files and use a new output directory. Keep the HTTP diagnostic endpoints on loopback. This command starts local processes and does not provision cloud resources.

```bash
cd "$T/kit"
set -euo pipefail
source /opt/rlt-runtime/scripts/bootstrap.sh
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 TZ=UTC VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
py=/opt/rlt-runtime/venv/bin/python
out=$(mktemp -d /opt/pr4-c1.XXXXXXXX)
nvidia-smi topo -m > "$out/topology.log"
"$py" -uB h100/c1.py run "$out/runs" |& tee "$out/session.log"
"$py" -B h100/verify_c1.py "$out/runs"
```

1. **Serving measurements.** The [launcher](h100/c1.py) starts F, then G2. Each service runs W1 and W3 for three rounds with eight warmups and eight measured requests per window, at concurrency one. All 12 windows use the regular executor and scheduler. See the [recorded command lines](../../../data/pr4/c1/commands.json).
2. **Diagnostics.** Separate services run the first frozen prompt of each shape once in each profiler mode after warming up. Each session covers CPU and CUDA. Ops-only disables recording of shapes, memory and stacks. Full enables all three. Two ranks per request produce 16 original Kineto files. The diagnostic services also record scheduler, sampling, executor and worker timestamps.
3. **Scope.** This command measures F and G2. It leaves the original multi-client and native comparisons untouched. Each configuration starts once for timing. Reverse order and independent restarts would be needed to quantify startup-order effects.

## Analyze a new capture

Run from the same shell. Use a Python environment with NumPy and Matplotlib for plotting. Leave Python assertions enabled. Keep the original service logs, `clock.json`, `passed.json` and all worker trace files together.

```bash
cd "$HERE"
python3 -B analyze.py "$out/runs" "$out/tables"
python3 -B compare.py "$out/tables"
python3 -B handoff.py "$out/runs" "$out/tables"
python3 -B extract.py "$out/runs" "$out/tables"
python3 -B draw.py "$out/tables" "$out/plots"
```

[analyze.py](analyze.py) correlates pass ranges with CPU launches and GPU work. [compare.py](compare.py) matches the client requests by case, round and prompt index. [handoff.py](handoff.py) verifies graph-specific ordering in both modes. [extract.py](extract.py) exports the four relative-time trace excerpts and compares the device boundaries to the stage table. Its optional third argument accepts the original private tarball when the local runs folder contains only metadata. In that mode, place the original [trace inventory](../../../data/pr4/c1/traces.csv) in the analysis directory to verify all input trace hashes.

Use the unprofiled measurements for rates and latency. The profiles show ordering and work distribution. Instrumentation affects elapsed time in both modes. See [the data dictionary](../../../data/pr4/c1/README.md) for origins, exclusions and units.
