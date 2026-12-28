#!/usr/bin/env bash
# Staged #315 diagnostic. No networking or service operations. Use bash, not sh.
set -euo pipefail
umask 077
die() { echo "BLOCKED $*" >&2; exit 1; }
# Keep the assigned node and prior run paths out of the public branch.
[[ $# == 4 && ( $1 == probe || $1 == pair ) ]] || die "usage: bash $0 probe|pair HOST IPV4 PHASE3_DIR"
mode=$1
node=$(hostname -s)
ips=$(ip -o -4 addr show)
[[ ${node,,} == "${2,,}" && $ips == *" $3/"* ]] || die wrong_host
PROFILE_REFERENCE=$(realpath -m -- "$4")
export PROFILE_REFERENCE
source_dir=$(cd "$(dirname "$0")" && pwd -P)
cd /home/extra/glm54_work
exec 9>.glm54-315-phase3.lock
flock -n 9 || die already_running
export RLT_SHAREGPT_PATH=${RLT_SHAREGPT_PATH:-"$PWD/data/sharegpt-seed0.json"}
pin=ff603f6c2123d5387f6e14b6010ab8d30f72731d
tree=386c657cd293a74f5a521198cb3857ca9f26ff01
if [[ $mode == pair ]]; then
    export GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1
    [[ -r "$PROFILE_REFERENCE/run/summary.json" && -r "$RLT_SHAREGPT_PATH" ]] || die missing_inputs
    [[ $(git -C "$PROFILE_REFERENCE/repo" rev-parse "$pin^{tree}") == "$tree" ]] || die missing_product
fi
work=$(mktemp -d "$PWD/profile315.$mode.XXXXXXXX")
echo "WORK=$work"
echo "LOG=$work/console.log"
target=$work/tools/experiments/glm54_w
mkdir -p "$target"
touch "$target/../__init__.py" "$target/__init__.py"
cp "$source_dir"/{bootstrap,check_sharegpt,host,measure,npu_inventory,plan,report,worker,profile_groups,profile_host,profile_run,profile_report,profile_worker}.py "$target/"
(cd "$target" && sha256sum ./*.py) > "$work/harness.sha256"
run_profile() {
    set -euo pipefail
    trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ)"; echo "LAUNCHER_EXIT=$rc"; echo "$rc" > "$work/exit.code"' EXIT
    trap '' HUP
    echo "START_UTC=$(date -u +%FT%TZ) MODE=$mode"
    echo "HARNESS_SHA=$(git -C "$source_dir" rev-parse HEAD 2>/dev/null || echo local)"
    if [[ $mode == pair ]]; then
        echo "PRODUCT_SHA=$pin TREE=$tree"
        # Read committed files only. The previous run and its runtime/ stay untouched.
        mkdir "$work/repo"
        git -C "$PROFILE_REFERENCE/repo" archive "$pin" | tar -xf - -C "$work/repo"
        (cd "$work/repo" && find vllm_rlt -type f -print0 | sort -z | xargs -0 sha256sum) > "$work/product.sha256"
    fi
    rc=0
    python3 -I -B -u "$target/profile_host.py" "$mode" || rc=$?
    if [[ $mode == pair ]]; then
        if (cd "$work/repo" && sha256sum -c --quiet "$work/product.sha256"); then
            echo "PRODUCT_FILES=UNCHANGED"
        else
            echo "PRODUCT_FILES=REVIEW"
            if [[ $rc == 0 ]]; then rc=2; fi
        fi
    fi
    exit "$rc"
}
if [[ $mode == probe ]]; then
    set +e
    (run_profile) </dev/null >"$work/console.log" 2>&1
    rc=$?
    tail -n 15 "$work/console.log"
    if [[ -s "$work/run/feedback.txt" ]]; then cat "$work/run/feedback.txt"; fi
    exit "$rc"
else
    (run_profile) </dev/null >"$work/console.log" 2>&1 &
    pid=$!
    echo "$pid" > "$work/pid"
    echo "PID=$pid FEEDBACK=$work/run/feedback.txt"
fi
