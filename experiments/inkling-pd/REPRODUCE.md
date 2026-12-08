# Reproduction and version boundaries

The [feature example](../../examples/inkling_pd/README.md) runs one request on the proposed integration. Historical runs used separate pinned checkouts. The [version manifest](VERSION-MANIFEST.json) records the integration head, base, production and harness revisions, archive sizes and checksums. Archive-relative locators in [the index](EVIDENCE-INDEX.csv) identify original files. Machine-specific roots and hardware UUIDs have been omitted from the public export.

## Hardware, software and checkpoint

- RTX 3080: four 20 GB GPUs. The tmpfs campaign used P(TP2)+D(TP2), and measured single TP2, dual TP2 and TP4 controls. The separate native run used CPU offloading and a shared filesystem. Its image digest and both role configurations are in the [launch record](evidence/rtx3080-native-launch.txt). Its exact vLLM Git revision is unknown.
- H100: two 80 GB SXM devices, NV18 between GPUs, local SSD for Python and model. Native vLLM 0.35.0rc0 at `6b013f57739fd3d7d3d009921b5391b27825cc49`, torch 2.14.0+cu130, CUDA 13.0, NIXL 1.5.2. All arms run Inkling-2 Mini VarLoop at full three-pass depth. A uses TP1. B, C and D use P(TP1)+D(TP1); native D disables RLT. The [launch record](data/h100/h100-launch.json) retains actual arguments, observer configuration and the source freeze.
- The public checkpoint revision is unconfirmed. Verify the complete checkpoint against [the file SHA-256 list](evidence/model-sha256.txt), including model weights, tokenizer and config. The freeze's model digest is specifically the SHA-256 of `config.json`.

## RTX 3080

Use the [original tmpfs launch and client](https://github.com/NEMOyota/vllm-rlt/tree/c3c96d71597aedf065a9d7e78355b733b73a7e97/examples/inkling_pd) and the archived native command above. The 36 RLT primary windows cover 128/128, 4096/128 and 1024/512, each at C1/C4/C8. Six RLT repeat windows and nine native windows are identified in the [per-window data](data/rtx3080/rtx3080-windows.csv). The native clients sent eight requests, enabled prefix caching and used a different prompt generator. The nonstreaming native client gives no ITL measurement.

## H100 Lite

Use the original [harness checkout](https://github.com/NEMOyota/vllm-rlt/tree/635104387e9fee56ca32a38aca010393075985a4) with the validated Python environment, local model directory and RLT entry point installed. Confirm the checkpoint and package hashes against the [installed lock](evidence/installed-lock.json). Start in the evidence directory. The following is the historical launch sequence for a separate machine with two available H100s. Set SRC to the absolute path of the harness checkout and MODEL_DIR to the local checkpoint.

```bash
export SRC=/path/to/pinned/harness MODEL_DIR=/path/to/local/checkpoint
test "$(git -C "$SRC" rev-parse HEAD)" = 635104387e9fee56ca32a38aca010393075985a4
export PYTHONPATH="$SRC:$SRC/examples/inkling_pd/h100:$SRC/examples/inkling_pd"
export RLT_SOURCE_COMMIT=54949126123abd0bf77f7aa2338062550bb10318
run_dir=$(mktemp -d ./h100-lite.XXXXXX)
cp scripts/lite/* "$run_dir/"
cd "$run_dir"
python "$SRC/examples/inkling_pd/h100/qualification.py" native-startup --out smoke-D --port 20780 &&
python enable-telemetry.py &&
VLLM_LOGGING_CONFIG_PATH="$PWD/plugin-logger.json" python lite.py &&
python cell_results.py "$PWD"
```

The [manifest](scripts/lite/GATE5-LITE-MATRIX.json) pins 48 windows and their request plans. The [runner](scripts/lite/lite.py) preserves native smoke, arm warmups, serving order and telemetry boundaries. Both rounds use 32 requests per arm/shape/concurrency. Throughput is the arithmetic mean of the two window rates. Latency percentiles pool the underlying requests or token intervals. The seven dual-colocated exploratory windows are in a [separate table](data/h100/h100-dual-colocated-exploratory.csv). See the [benchmark report](BENCHMARK-REPORT.md) for first-token semantics and sample limitations.

## Offline figures and checks

Install NumPy and Matplotlib in a Python environment, then run `python scripts/figures.py` from this directory to regenerate all six PNGs. The input [CSVs](data) contain the numeric values, including failed and unavailable measurements where applicable. The transport comparison uses matched client timestamps. Backend event durations and the complete client handoff interval have different boundaries.

## Integration checks

The feature head passed 27 PD-specific CPU tests. The full suite passed 593 tests and skipped 200 with GPU tests disabled and the historical CPU-only setup explicitly selecting the CPU device. Before selecting the CPU device, six CLI/device-detection tests failed on the GPU-less host. The changed Python files passed Ruff lint and format checks. Eight launch argument combinations were checked offline. No historical GPU measurements were repeated at the feature head.
