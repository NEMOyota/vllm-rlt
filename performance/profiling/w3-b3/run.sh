#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
: "${MODEL:?请设置 MODEL 为本地 Ouro-1.4B 权重目录}"
: "${OUT:?请设置 OUT 为仓库外的足量空间结果目录}"
MODEL=$(realpath -e "$MODEL")
OUT=$(realpath -m "$OUT")
case "$OUT/" in "$repo/"*) echo 'Use a result directory outside the git checkout.' >&2; exit 2 ;; esac
case "${1:-}" in
    "") layout=serial ;;
    --parallel) layout=parallel ;;
    *) echo 'Usage: run.sh [--parallel]' >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2
if [[ $layout == parallel ]]; then
    declare -A cards=([ops-only]=${OPS_CARD:-2} [full]=${FULL_CARD:-3})
    declare -A cpus=([ops-only]=${OPS_CPUS:-48-71} [full]=${FULL_CPUS:-72-95})
else
    declare -A cards=([ops-only]=${CARD:-2} [full]=${CARD:-2})
    declare -A cpus=([ops-only]=${CPUS:-48-71} [full]=${CPUS:-48-71})
fi
PY=${PYTHON:-python}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/code" "$OUT/private" "$OUT/public"
exec 8>"$OUT/.lock"
flock -n 8 || { echo "Another capture owns $OUT" >&2; exit 1; }
base=4821d47cec92aa1d7d2ec4be5f589d19b2794ae3
final=145e71fdae0d156712cbac1233d0b6feceec83fa
harness=adbb3c3702eb2cfcd9038ce844864579a9c8bd56
for rev in "$base" "$final" "$harness"; do
    if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then git -C "$repo" fetch --depth=1 origin "$rev"; fi
    wt="$OUT/code/$rev"
    if [[ ! -d "$wt" ]]; then git -C "$repo" worktree add --detach "$wt" "$rev"; fi
    [[ $(git -C "$wt" rev-parse HEAD) == "$rev" && -z $(git -C "$wt" status --porcelain) ]]
done
# Verify model and pin the job identity once, before either profiler loads the weights.
"$PY" "$here/capture.py" preflight "$MODEL" "$OUT" "$repo" "$layout" \
    "${cards[ops-only]}" "${cpus[ops-only]}" "${cards[full]}" "${cpus[full]}"

capture_target() (
    local mode=$1 window=$2 arm=$3 rev=$base
    [[ $arm == A ]] || rev=$final
    local dir="$OUT/private/$mode-$window-$arm"
    mkdir -p "$dir"
    export ASCEND_RT_VISIBLE_DEVICES=${cards[$mode]}
    if [[ ! -f "$dir/request.json" ]]; then
        if [[ -e "$dir/raw" ]]; then echo "Incomplete capture preserved: $dir" >&2; return 1; fi
        echo "Capturing $mode $window $arm on physical NPU $ASCEND_RT_VISIBLE_DEVICES"
        taskset -c "${cpus[$mode]}" "$PY" "$here/capture.py" collect "$MODEL" "$OUT" "$repo" \
            "$OUT/code/$rev" "$OUT/code/$harness" "$dir" "$arm" "$mode" "$window" \
            > >(tee "$dir/capture.log") 2>&1 || return 1
    fi
    "$PY" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["verdict"] != "MATCH")' "$dir/request.json"
)

export_target() (
    local mode=$1 dir="$OUT/private/$1-$2-$3"
    export ASCEND_RT_VISIBLE_DEVICES=${cards[$mode]}
    taskset -c "${cpus[$mode]}" "$PY" "$here/capture.py" export "$dir" > >(tee -a "$dir/export.log") 2>&1 || return 42
    taskset -c "${cpus[$mode]}" "$PY" "$here/analyze.py" extract "$dir" "$OUT/public" > >(tee -a "$dir/analysis.log") 2>&1 || return 43
)

run_modes() {
    local window arm mode pid rc
    local -a active=("$@") next=() fallback=() pids=()
    for window in request short; do
        if [[ $window == short ]]; then active=("${fallback[@]}"); fi
        for arm in A D; do
            (( ${#active[@]} )) || break
            pids=()
            for mode in "${active[@]}"; do
                capture_target "$mode" "$window" "$arm" &
                pids+=("$!")
            done
            rc=0
            for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
            (( rc == 0 )) || return "$rc"
            # Barrier: no offline export or trace analysis overlaps a timed target.
            next=()
            for mode in "${active[@]}"; do
                if export_target "$mode" "$window" "$arm"; then
                    next+=("$mode")
                else
                    rc=$?
                    [[ $window == request ]] || return "$rc"
                    echo "$mode $arm: preserving failed whole-window export; scheduling its short A/D pair." >&2
                    fallback+=("$mode")
                fi
            done
            active=("${next[@]}")
        done
    done
}

if [[ $layout == parallel ]]; then
    run_modes ops-only full
else
    run_modes ops-only
    run_modes full
fi
"$PY" "$here/analyze.py" report "$OUT/public"
