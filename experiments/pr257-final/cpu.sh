#!/usr/bin/env bash
# Run inside the pinned runtime. Mount the immutable candidate at /src and a fresh directory at /out.
set -eu -o pipefail
cd /src
: "${OUT:=/out}"
test -d "$OUT" && test -z "$(ls -A "$OUT")"
run() {
  local label=$1 rc=0
  shift
  "$@" >"$OUT/$label.log" 2>&1 || rc=$?
  echo "$rc" >"$OUT/$label.rc"
}
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' VLLM_PLUGINS='' HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
run environment python -c 'import torch,vllm,vllm_rlt;from vllm.v1.engine.core import EngineCore; print(torch.__version__, vllm.__version__, vllm_rlt.__file__)'
test "$(cat "$OUT/environment.rc")" = 0 || exit 2
node=tests/plugin/test_cuda_graph_execution.py::test_inkling_tp_padding_qualifies_model_and_cache_owners
run eligibility python -m pytest -q -p no:cacheprovider "$node"
# Keep the candidate test; revert ONLY the model predicate to its parent in a private copy.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -r /src/vllm_rlt "$work"
cp -r /src/tests /src/pyproject.toml "$work/"
cp /negative/model_state.py "$work/vllm_rlt/models/inkling2/"
cd "$work"
run eligibility-reverted env PYTHONPATH="$work:$PYTHONPATH" python -m pytest --import-mode=importlib -q -p no:cacheprovider "$work/$node"
cd /src
for n in 2 4; do run "gloo$n" timeout 160 python /tools/rank-control.py "$n" "$OUT/gloo$n"; done
run pytest timeout 1800 python -m pytest -q -rs -p no:cacheprovider
