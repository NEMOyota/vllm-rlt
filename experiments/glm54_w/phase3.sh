#!/usr/bin/env bash
# Only "run HOST IPV4" touches the container. The other modes use host Python only.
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
[[ $# == 3 && $1 == run ]] || die "usage: bash $0 check | run HOST IPV4 | report WORK"
node=$(hostname -s)
ips=$(ip -o -4 addr show)
[[ ${node,,} == "${2,,}" && $ips == *" $3/"* ]] || die wrong_host
exec 9>.glm54-315-phase3.lock
flock -n 9 || die already_running
export GIT_TERMINAL_PROMPT=0
work=$(mktemp -d "$PWD/p3-optimized.XXXXXXXX")
echo "WORK=$work"
echo "LOG=$work/console.log"
(
    trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ)"; echo "LAUNCHER_EXIT=$rc"; echo "$rc" > "$work/exit.code"' EXIT
    trap '' HUP
    echo "START_UTC=$(date -u +%FT%TZ)"
    python3 -I -B -u "$src" run --work "$work"
) </dev/null >"$work/console.log" 2>&1 &
pid=$!
echo "$pid" > "$work/pid"
echo "PID=$pid"
echo "REPORT=$work/run/three-way.md PROFILE=$work/run/profile.json"
