#!/usr/bin/env bash
set -euo pipefail
: "${VIRTUAL_ENV:?activate the dedicated H100 CUDA 13 venv first}"
: "${MODEL_DIR:?set the local pinned Inkling model path}"
test -r "$MODEL_DIR/config.json"
# Allow unpacked source distributions as well as Git checkouts.
root=$(cd "$(dirname "$0")/../../.." && pwd)
wheel_dir=${WHEELHOUSE:-"$PWD/h100-wheels"}
python "$root/examples/inkling_pd/h100/prepare_wheels.py" "$wheel_dir"
python -m pip install "$wheel_dir"/vllm-0.35.0rc0-*.whl "$wheel_dir"/nixl*-1.5.2-*.whl
python -m pip install --no-build-isolation --no-deps -e "$root"
python -m pip check
python - <<'PY'
from importlib.metadata import version
import torch
from nixl import nixl_agent
assert torch.version.cuda and torch.version.cuda.split(".")[0] == "13", torch.version.cuda
assert version("nixl-cu13") == "1.5.2"
assert version("vllm").split("+")[0] == "0.35.0rc0"
assert nixl_agent.__module__.startswith("nixl_cu13"), nixl_agent.__module__
PY
command -v nsys
command -v nvidia-smi
if command -v ucx_info >/dev/null; then ucx_info -d; fi
