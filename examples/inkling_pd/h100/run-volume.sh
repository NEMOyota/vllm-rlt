#!/usr/bin/env bash
set -euo pipefail
gate=${1:?expected init, short, chunk, life or perf-two}
case "$gate" in init|short|chunk|life|perf-two) ;; *) exit 2 ;; esac
out=$(realpath -m "${2:?expected a new output directory on the network volume}")
src=$(cd "$(dirname "$0")/../../.." && pwd)
venv=${H100_VENV:-/workspace/environments/h100-venv}
export PATH="$venv/bin:$PATH" MODEL_DIR=${MODEL_DIR:-/workspace/models/inkling-mini-varloop}
export VIRTUAL_ENV="$venv" CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -r "$MODEL_DIR/config.json"
test ! -e "$out"
mkdir -p "$(dirname "$out")"
overlay=$(mktemp -d "$(dirname "$out")/inkling-import.XXXXXX")
trap 'rm -rf -- "$overlay"' EXIT
cp -r "$src/vllm_rlt" "$overlay/"
# Python-only patch. Resolve the installed extension outside the source checkout.
extension=$("$venv/bin/python" -I -c 'from importlib.util import find_spec; print(find_spec("vllm_rlt._C").origin)')
test -r "$extension"
ln -sf "$extension" "$overlay/vllm_rlt/$(basename "$extension")"
export PYTHONPATH="$overlay"
export RLT_SOURCE_COMMIT=${RLT_SOURCE_COMMIT:-$(git -C "$src" rev-parse HEAD)}
cd "$overlay"
"$venv/bin/python" -c 'import torch, vllm_rlt._C; from pathlib import Path; from vllm_rlt.worker import pd; assert Path(pd.__file__).resolve().is_relative_to(Path.cwd())'
"$venv/bin/python" "$src/examples/inkling_pd/h100/run.py" "$gate" "$out"
