#!/usr/bin/env bash
# Reproduce PR-local checks in a provisioned CI environment. No GPU or downloads.
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "${1:?path to the feature checkout}" && pwd)
dir=$(realpath -m "${2:?path to a new results directory}")
mode=${3:-offline}
cd "$repo"
test "$(git rev-parse HEAD)" = df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba
test -z "$(git status --porcelain --untracked-files=all -- vllm_rlt tests examples)"
case $mode in offline|ci|host) ;; *) exit 2;; esac
mkdir "$dir"
export CUDA_VISIBLE_DEVICES="" VLLM_PLUGINS="" VLLM_TARGET_DEVICE=cpu OMP_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo${VLLM_SOURCE:+:$VLLM_SOURCE}${PYTHONPATH:+:$PYTHONPATH}"
if [[ $mode == ci ]]; then
    : "${VLLM_SOURCE:?set VLLM_SOURCE to the vLLM 6b013f5 repository root}"
    export MYPYPATH="$VLLM_SOURCE"
    git diff --check 22e334ebfae753d77e1c81b03bc8cc7e4c4234ca..HEAD
    ruff check --no-cache .
    ruff format --no-cache --check .
    git ls-files -z -- 'csrc/*.cpp' 'csrc/*.h' 'csrc/*.cu' | xargs -0 -r clang-format --dry-run --Werror
    python "$here/diagnostics/verifyenv.py"
    python -m mypy
    python -m pytest -q -p no:cacheprovider --junitxml="$dir/pd.xml" tests/plugin/test_pd_nixl.py tests/plugin/test_pd_decode_graphs.py
    python -m pytest -q -rs -p no:cacheprovider --junitxml="$dir/full.xml"
    python .github/scripts/check_doc_links.py
    for script in examples/*.sh examples/inkling_pd/*.sh benchmarks/run-serving.sh; do bash -n "$script"; done
    python "$here/diagnostics/coverage.py" "$repo" > "$dir/coverage.csv"
    cmp "$dir/coverage.csv" "$here/checks/cpu/coverage.csv"
fi
export PYTHONPATH="$PYTHONPATH:$here/diagnostics:$here/qualification"
# The historical evidence branch itself contains an older tests/ tree. Pin
# the pytest config and prefer the actual PR checkout in all imports.
tests=(python -m pytest -q -p no:cacheprovider -c "$repo/pyproject.toml" --import-mode=importlib)
if [[ $mode == host ]]; then
    export PD261_RECORD="$dir/direct.json"
    unset PD261_OBSERVER
    "${tests[@]}" "$here/diagnostics/test_read_cancel.py"
    export PD261_RECORD="$dir/observer.json" PD261_OBSERVER="$dir/events"
    "${tests[@]}" "$here/diagnostics/test_read_cancel.py"
    exit
fi
python "$here/qualification/qualify.py" dry --source "$repo"
for kind in native rlt; do
    PYTHONPATH="$here/qualification/meta:$PYTHONPATH" python "$here/qualification/check_parser.py" "$repo" "$kind"
done
python "$here/diagnostics/contract_audit.py"
python "$here/diagnostics/check-sse.py"
"${tests[@]}" "$here/diagnostics/test_transfer_annotations.py" "$here/qualification/test_offline.py"
python "$here/diagnostics/verify.py"
python "$here/replay/build.py" --source "$repo" --out "$dir/kit"
cd "$dir/kit"
python -B -m unittest discover -s post -p 'test_*.py'
bash launch/qualified-run.sh check
