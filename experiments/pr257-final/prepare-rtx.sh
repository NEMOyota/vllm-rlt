#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
root=${1:?new run directory}
mkdir "$root"
mkdir -p "$root"/{src,base,negative,tools,cpu}
git -C "$repo" archive 8388958292cc0fad05e630ef9bfb8dc3550108a2 | tar xf - -C "$root/src"
git -C "$repo" archive 704326a12f8a5ca5fc2cd3bdcbd04456931534d5 vllm_rlt | tar xf - -C "$root/base"
git -C "$repo" show 8388958^:vllm_rlt/models/inkling2/model_state.py >"$root/negative/model_state.py"
git -C "$repo" show ddd9603:experiments/rtx3080-phase-b/rank-control.py > "$root/tools/rank-control.py"
mkdir -p "$root/tools/experiments"
"$here/prepare-kit.sh" "$root/tools/experiments/h100-tp2-qualification"
cp "$here"/*.py "$here"/*.sh "$root/tools/"
