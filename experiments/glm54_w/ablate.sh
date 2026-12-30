#!/usr/bin/env bash
# One named comparison, or an explicit series of independent comparisons.
set -euo pipefail
umask 077
die() { echo "BLOCKED $*" >&2; exit 1; }
src=$(cd "$(dirname "$0")" && pwd -P)/ablate.py
if [[ ${1:-list} == list ]]; then exec python3 -I -B "$src" list "${@:2}"; fi
[[ $# -ge 3 && $# -le 5 ]] || die "usage: bash $0 TOPIC HOST IPV4 [1|3] [--isolated]"
topic=$1
case "$topic" in
    p14|p15-pair|pr2-moe) src="$(dirname "$src")/comm_host.py" ;;
esac
waves=${4:-1}
[[ $waves == 1 || $waves == 3 ]] || die invalid_waves
[[ $# -lt 5 || $5 == --isolated ]] || die invalid_mode
python3 -I -B "$src" list "$topic" "${@:5}" || die unknown_topic
node=$(hostname -s)
ips=$(ip -o -4 addr show)
[[ ${node,,} == "${2,,}" && $ips == *" $3/"* ]] || die wrong_host
cd /home/extra/glm54_work
exec 9>.glm54-315-phase3.lock
flock -n 9 || die already_running
export RLT_SHAREGPT_PATH=${RLT_SHAREGPT_PATH:-"$PWD/data/sharegpt-seed0.json"}
export GIT_TERMINAL_PROMPT=0
work=$(mktemp -d "$PWD/abl.$topic.XXXXXXXX")
echo "WORK=$work"
echo "LOG=$work/console.log"
(
    trap 'rc=$?; echo "LAUNCHER_EXIT=$rc"; echo "$rc" > "$work/exit.code"' EXIT
    trap '' HUP
    rc=0
    python3 -I -B -u "$src" run "$topic" --work "$work" --waves "$waves" "${@:5}" || rc=$?
    echo "ABLATION_EXIT=$rc"
    exit "$rc"
) </dev/null >"$work/console.log" 2>&1 &
pid=$!
echo "$pid" > "$work/pid"
echo "PID=$pid"
if [[ $topic == pr2-moe || $topic == p13 ]]; then
    echo "FEEDBACK=$work/p13/feedback.json"
    echo "PROFILE=$work/p13/profile.json"
    if [[ $topic == pr2-moe ]]; then echo "HCCL=$work/p14/feedback.json"; fi
elif [[ $topic == p15 ]]; then
    echo "FEEDBACK=$work/p15/feedback.json"
    echo "PROFILE=$work/p15/profile.json"
elif [[ $topic == v4 ]]; then
    echo "FEEDBACK=$work/routes/feedback.json"
elif [[ $topic == p12 ]]; then
    echo "FEEDBACK=$work/p12/feedback.json"
    echo "PROFILE=$work/p12/profile.json"
elif [[ $topic == v71 ]]; then
    echo "FEEDBACK=$work/pw_profile/feedback.json"
    echo "PROFILE=$work/pw_profile/profile.json"
elif [[ $topic == v8 ]]; then
    echo "FEEDBACK=$work/pw_mix/feedback.json"
elif [[ $topic == p10 ]]; then
    echo "FEEDBACK=$work/adaptive/feedback.json"
elif [[ $topic == v9 ]]; then
    echo "FEEDBACK=$work/pw_budget/feedback.json"
elif [[ $topic == v7 ]]; then
    echo "FEEDBACK=$work/piecewise/feedback.json"
elif [[ $topic == v6 ]]; then
    echo "FEEDBACK=$work/pure/feedback.json"
elif [[ $topic == v5 ]]; then
    echo "FEEDBACK=$work/capacity/feedback.json"
elif [[ $topic == v5ref ]]; then
    echo "FEEDBACK=$work/stock/feedback.json"
elif [[ $topic == p0 || $topic == pr* || $topic == v2 || $topic == v3 ]]; then
    echo "FEEDBACK=$work/*/feedback.json"
else
    echo "FEEDBACK=$work/$topic/feedback.json"
fi
