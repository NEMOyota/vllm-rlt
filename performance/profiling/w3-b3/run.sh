#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
: "${MODEL:?请设置 MODEL 为本地 Ouro-1.4B 权重目录}"
: "${OUT:?请设置 OUT 为仓库外的足量空间结果目录}"
MODEL=$(realpath -e "$MODEL")
OUT=$(realpath -m "$OUT")
case "$OUT/" in "$repo/"*) echo 'Use a result directory outside the git checkout.' >&2; exit 2 ;; esac
export ASCEND_RT_VISIBLE_DEVICES=${CARD:-2}
case "$ASCEND_RT_VISIBLE_DEVICES" in ''|*[!0-9]*) echo 'Choose one physical card.' >&2; exit 2 ;; esac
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
"$PY" "$here/capture.py" preflight "$MODEL" "$OUT" "$repo"
job() {
    local mode=$1 window=$2 arm=$3 rev=$base
    if [[ $arm == D ]]; then rev=$final; fi
    local dir="$OUT/private/$mode-$window-$arm"
    mkdir -p "$dir" || return 1
    if [[ ! -f "$dir/request.json" ]]; then
        if [[ -e "$dir/raw" ]]; then echo "Incomplete capture preserved: $dir" >&2; return 1; fi
        taskset -c "${CPUS:-48-71}" "$PY" "$here/capture.py" collect "$MODEL" "$OUT" "$repo" "$OUT/code/$rev" "$OUT/code/$harness" "$dir" "$arm" "$mode" "$window" > >(tee "$dir/capture.log") 2>&1 || return 1
    fi
    "$PY" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["verdict"] != "MATCH")' "$dir/request.json" || return 1
    "$PY" "$here/capture.py" export "$dir" > >(tee -a "$dir/export.log") 2>&1 || return 42
    "$PY" "$here/analyze.py" extract "$dir" "$OUT/public" > >(tee -a "$dir/analysis.log") 2>&1 || return 43
}
for mode in ops-only full; do
    gap=0
    for arm in A D; do
        if job "$mode" request "$arm"; then :; else
            rc=$?
            if [[ $rc != 42 && $rc != 43 ]]; then exit "$rc"; fi
            echo "$mode $arm: whole-window export or event analysis failed; preserving the raw capture." >&2
            gap=1; break
        fi
    done
    if (( gap )); then
        # Match both arms on the same last chunk and first completed decode iteration.
        for arm in A D; do job "$mode" short "$arm" || exit $?; done
    fi
done
"$PY" "$here/analyze.py" report "$OUT/public"
