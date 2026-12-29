#!/usr/bin/env bash
# Queue one full comparison behind a running Phase 3 or ablation session.
set -euo pipefail
umask 077
die() { echo "BLOCKED $*" >&2; exit 1; }
src=$(cd "$(dirname "$0")" && pwd -P)/phase3.py
if [[ $# == 2 && $1 == report ]]; then
    exec python3 -I -B "$src" report --work "$2"
fi
cd /home/extra/glm54_work
export RLT_SHAREGPT_PATH=${RLT_SHAREGPT_PATH:-"$PWD/data/sharegpt-seed0.json"}
if [[ $# == 1 && $1 == check ]]; then
    exec python3 -I -B "$src" check
fi
[[ $# == 1 && $1 == queue ]] || die "usage: bash $0 check | queue | report WORK"
node=$(hostname -s)
ips=$(ip -o -4 addr show)
case ${node,,} in
    server-a-3) export W_PHASE3_VARIANT=A; expected=6.1.48.113 ;;
    server-a-4) export W_PHASE3_VARIANT=D; expected=6.1.48.114 ;;
    *) die wrong_host ;;
esac
[[ $ips == *" $expected/"* ]] || die wrong_host
# Hold the queue slot across the wait and the job. Never take the old job's lock by force.
exec 8>.glm54-p11-full.lock
flock -n 8 || die already_queued
exec 9>.glm54-315-phase3.lock
export GIT_TERMINAL_PROMPT=0
work=$(mktemp -d "$PWD/p3-p11-$W_PHASE3_VARIANT.XXXXXXXX")
echo "HOST=$node VARIANT=$W_PHASE3_VARIANT CASES=14 WAVES=3"
echo "WORK=$work"
echo "LOG=$work/console.log"
(
    trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ)"; echo "LAUNCHER_EXIT=$rc"; echo "$rc" > "$work/exit.code"' EXIT
    trap '' HUP
    echo "QUEUED HOST=$node VARIANT=$W_PHASE3_VARIANT CASES=14 WAVES=3"
    flock -x 9
    [[ ! -e $work/STOP ]] || exit 3
    echo "START_UTC=$(date -u +%FT%TZ)"
    python3 -I -B -u "$src" run --work "$work"
) </dev/null >"$work/console.log" 2>&1 &
pid=$!
echo "$pid" > "$work/pid"
echo "PID=$pid"
echo "REPORT=$work/run/three-way.md PROFILE=$work/run/profile.json"
