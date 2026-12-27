#!/usr/bin/env bash
# Clone the evidence branch with depth >= 2 into a fresh private WORK/tools.
# The parent commit is the only backend used. No install and no service starts.
set -euo pipefail
umask 077
fail() { echo "BLOCKED $*" >&2; exit 1; }
tools=$(cd "$(dirname "$0")/../.." && pwd -P)
work=$(dirname "$tools")
[[ ${tools##*/} == tools && ! -e "$work/repo" && ! -e "$work/run" ]] || fail fresh_work_required
pin=ff603f6c2123d5387f6e14b6010ab8d30f72731d
tree=386c657cd293a74f5a521198cb3857ca9f26ff01
base=ba106d4f88f91d397751af9ee76472106d8c5785
native=${1:?provide the earlier full run directory}
shift
[[ $(git -C "$tools" rev-parse HEAD^) == "$pin" && -z $(git -C "$tools" status --porcelain) ]] || fail tool_checkout
exec 9>"$work/../.glm54-315-phase3.lock"
flock -n 9 || fail already_running
echo "WORK=$work"
echo "LOG=$work/console.log"
(
    set -euo pipefail
    trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ)"; echo "LAUNCHER_EXIT=$rc"; echo "$rc" > "$work/exit.code"' EXIT
    trap '' HUP
    echo "START_UTC=$(date -u +%FT%TZ)"
    echo "PLAN=full ONLY_ARM=rlt_tp8 PRODUCT_SHA=$pin TREE=$tree HARNESS_SHA=$(git -C "$tools" rev-parse HEAD)"
    timeout 240 git -C "$tools" -c core.hooksPath=/dev/null worktree add -q --detach "$work/repo" "$pin"
    check_product() {
        [[ $(git -C "$work/repo" rev-parse HEAD) == "$pin" &&
           $(git -C "$work/repo" rev-parse 'HEAD^{tree}') == "$tree" &&
           -z $(git -C "$work/repo" status --porcelain) ]] || fail product_mismatch
    }
    check_product
    (cd "$tools" && sha256sum experiments/glm54_w/*.py) > "$work/harness.sha256"
    python3 -I -B "$tools/experiments/glm54_w/host.py" full --exclusive --commit "$pin" "$@"
    check_product
    python3 -I -B "$tools/experiments/glm54_w/historical.py" "$work" "$pin" "$native" "$base"
) </dev/null >"$work/console.log" 2>&1 &
pid=$!
echo "$pid" > "$work/pid"
echo "PID=$pid see $work/console.log and $work/exit.code"
