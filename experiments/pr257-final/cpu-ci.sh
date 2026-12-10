#!/usr/bin/env bash
# Same CPU test contract as .github/workflows/cpu-tests.yml. Use its pinned dependencies.
set -euo pipefail
cd "${CANDIDATE:?frozen candidate worktree}"
test "$(git rev-parse HEAD)" = 8388958292cc0fad05e630ef9bfb8dc3550108a2
: "${PINNED_VLLM:?pinned vLLM source directory}"
: "${OUT:?new evidence directory}"
mkdir "$OUT"
export VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
export PYTHONPATH="$PINNED_VLLM" MYPYPATH="$PINNED_VLLM"
python -c 'import vllm,torch;from vllm.v1.engine.core import EngineCore;print(vllm.__version__,torch.__version__)' >"$OUT/environment.log" 2>&1
python -m pytest -q -rs >"$OUT/full-ci.log" 2>&1
python -m mypy >"$OUT/mypy.log"
python -m ruff check . >"$OUT/ruff-check.log"
python -m ruff format --check . >"$OUT/ruff-format.log"
git ls-files -z -- 'csrc/*.cpp' 'csrc/*.h' 'csrc/*.cu' | xargs -0 clang-format --dry-run --Werror
python .github/scripts/check_doc_links.py
for f in examples/*.sh benchmarks/run-serving.sh; do bash -n "$f"; done
git diff --check
