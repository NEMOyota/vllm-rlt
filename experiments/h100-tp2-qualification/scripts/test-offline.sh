#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")/.." && pwd)
src=${PR257_SOURCE:?set PR257_SOURCE to the pinned Head checkout or restored repos/rlt-tp-padding}
python=${PYTHON:-python3}
cd "$kit"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$kit:$src${PYTHONPATH:+:$PYTHONPATH}"
"$python" -m unittest discover -s tests -v
for profile in quick core full;do "$python" runner.py --dry-run --profile "$profile" >/dev/null;done
