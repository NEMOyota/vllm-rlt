#!/usr/bin/env bash
# Scoped reservation of the original services. Can run the TP2 and TP4 stages independently.
set -euo pipefail
root=${1:?fresh experiment directory}
tp=${2:?2 or 4}
cd "$root"
native=inkling-tp2-rsz7yh
plugin=rlt-tp2-4uqsvg-stage-plugin
names=("$plugin")
devices=2,3
if [[ $tp == 4 ]]; then names+=("$native"); devices=0,1,2,3; elif [[ $tp != 2 ]]; then exit 2; fi
stage=${3:-history}
if [[ $tp == 2 && ( $stage == *calibration || $stage == prefix-control ) ]]; then names=("$native"); devices=0,1; fi
for g in ${devices//,/ }; do
  exec {fd}>"$root/gpu-$g.lock"
  flock -n "$fd"
done
log=$(mktemp -d "$root/reservation-tp$tp.XXXXXX")
model=/home/nemo/models/TML-d24-varloop-research/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2
declare -A oldport
reserved=()
restore() {
  local rc=$? restore_rc=0
  trap - EXIT
  set +e
  for c in "${reserved[@]}"; do
    docker start "$c" >>"$log/restoration.log" || { restore_rc=1; continue; }
    new=$(docker port "$c" 8000/tcp | head -1)
    if [[ $new != "${oldport[$c]}" ]]; then
      relay=/home/nemo/experiments/rlt-multitp.Bmzm3X/restore.py
      docker run -d --name "q257-relay-${log##*.}-${new##*:}" --network host --read-only --cap-drop ALL --user 65534:65534 --restart unless-stopped -v "$relay:/restore.py:ro" "$(docker inspect -f '{{.Image}}' "$native")" python /restore.py "${oldport[$c]##*:}" "${new##*:}" >>"$log/restoration.log" || restore_rc=1
    fi
  done
  for c in "${reserved[@]}"; do
    port=32777; [[ $c != "$native" ]] || port=32769
    for _ in {1..240}; do curl -fs --max-time 2 "http://127.0.0.1:$port/health" >/dev/null && break; sleep 2; done
    curl -fsS --max-time 60 "http://127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' -d '{"model":"inkling","prompt":[231,353],"temperature":0,"max_tokens":2,"ignore_eos":true,"return_token_ids":true}' > "$log/restored-$port.json" &&
      python3 -c "import json,sys; assert len(json.load(open(sys.argv[1]))['choices'][0]['token_ids'])==2" "$log/restored-$port.json" || restore_rc=1
  done
  echo "$restore_rc" >"$log/restore.rc"
  [[ $restore_rc = 0 ]] || exit 3
  exit "$rc"
}
trap restore EXIT
for c in "${names[@]}"; do
  oldport[$c]=$(docker port "$c" 8000/tcp | head -1)
  for i in 1 2; do
    curl -fsS --max-time 4 "http://${oldport[$c]}/metrics" >"$log/$c-$i.metrics"
    awk '/^vllm:num_requests_(running|waiting)\{/ {n++; if ($NF!=0) busy=1} END {exit (n!=2 || busy)}' "$log/$c-$i.metrics"
    sleep 1
  done
done
for c in "${names[@]}"; do reserved+=("$c"); docker stop -t 60 "$c" >>"$log/stopped"; done
run() {
  local rc=0
  python3 -u tools/gpu_case.py "$@" --root "$root" --model "$model" --image inkling-plugin:phase-b-53dstg --devices "$devices" >> "$log/cases.log" 2>&1 || rc=$?
  printf '%s %s\n' "$rc" "$*" >>"$log/cases.exit"
  # If startup failed, diagnose and repair the runner before occupying GPUs longer.
  [[ $rc = 0 ]]
}
if [[ $stage == single ]]; then
  shift 3
  [[ $# -ge 2 ]] || exit 2
  # gpu_case appends the reservation-owned root, image and device selection.
  if [[ $1 == tp1 && $tp == 2 ]]; then devices=${devices%%,*}; fi
  run "$@"
elif [[ $stage == *calibration ]]; then
  budgets=(156 146 140); extra=(); suffix=''
  if [[ $stage == short-calibration ]]; then
    budgets=(100 98 96); extra=(--prompt-length 8 --output-length 88 --live 8); suffix=-p8-o88-c8
  fi
  for n in "${budgets[@]}"; do
    run natural C --blocks "$n" "${extra[@]}"
    d=$(ls -td "$root"/runs/natural-tp"$tp"-C-async-"$n$suffix"/* | head -1)
    python3 tools/verify_trace.py natural "$d/data" >"$d/calibration.json"
    if python3 - "$d/calibration.json" <<'PYTEST'
import json,sys
r=json.load(open(sys.argv[1]))
assert any(v["committed"] and v["post_history_replays"] for v in r["victims"])
assert r["drain"]["waiting"] == r["drain"]["running"] == r["drain"]["kv"] == 0
PYTEST
    then
      printf '%s\n' "$n" >"$log/frozen-blocks"
      for sched in async sync; do
        flags=(); [[ $sched != sync ]] || flags+=(--sync)
        for arm in B C; do
          run natural "$arm" --blocks "$n" "${flags[@]}" "${extra[@]}"
          run natural "$arm" --blocks 3072 "${flags[@]}" "${extra[@]}"
        done
      done
      break
    fi
  done
elif [[ $stage == tp4-final || $stage == tp4-recovery ]]; then
  [[ $tp == 4 ]]
  failures=0
  if [[ $stage == tp4-final ]]; then
    run width C
    for arm in A C; do run forced "$arm" || failures=$((failures + 1)); done
    for arm in A C; do run cancel-free "$arm" || failures=$((failures + 1)); done
    for arm in A C; do run cancel "$arm" --sync || failures=$((failures + 1)); done
    bash tools/fail-stop-3080.sh "$root" "$devices" "$model" || failures=$((failures + 1))
  else
    # Keep the incomplete original; repeat only the client with the atomic boundary file.
    run cancel C --sync || failures=$((failures + 1))
  fi
  # TP4 short-conv pages hold four tokens vs eight on TP2. The 96-token
  # service rejected 100 blocks at startup. Try admissible plans independently.
  for probe in "168 8 88" "100 4 44" "94 4 40" "174 8 88"; do
    read -r n plen olen <<< "$probe"
    extra=(--prompt-length "$plen" --output-length "$olen" --live 8)
    run natural C --blocks "$n" "${extra[@]}" || continue
    d=$(ls -td "$root"/runs/natural-tp4-C-async-"$n"-p"$plen"-o"$olen"-c8/* | head -1)
    python3 tools/verify_trace.py capacity "$d/data" > "$d/calibration.json" || continue
    if python3 -c "import sys,json;r=json.load(open(sys.argv[1]));assert any(v['committed'] and v['post_history_replays'] for v in r['victims'])" "$d/calibration.json"; then
      echo "$n" >"$log/frozen-blocks"
      cp "$d/calibration.json" "$log/frozen-plan.json"
      for sched in async sync; do
        flags=(); [[ $sched != sync ]] || flags+=(--sync)
        for arm in B C; do
          for blocks in "$n" 3072; do
            run natural "$arm" --blocks "$blocks" "${flags[@]}" "${extra[@]}" || failures=$((failures + 1))
          done
        done
      done
      break
    fi
  done
  [[ -s $log/frozen-blocks ]] || failures=$((failures + 1))
  echo "$failures" >"$log/case-failures"
elif [[ $stage == tp4-sync-pressure ]]; then
  [[ $tp == 4 ]]
  for probe in "138 8 64 8" "100 4 44 8" "138 8 64 12"; do
    read -r tight plen olen live <<< "$probe"
    extra=(--sync --prompt-length "$plen" --output-length "$olen" --live "$live")
    run natural C --blocks "$tight" "${extra[@]}" || continue
    d=$(ls -td "$root"/runs/natural-tp4-C-sync-"$tight"-p"$plen"-o"$olen"-c"$live"/* | head -1)
    python3 tools/verify_trace.py capacity "$d/data" > "$d/calibration.json" || continue
    if python3 -c "import sys,json;r=json.load(open(sys.argv[1]));assert any(v['committed'] and v['post_history_replays'] for v in r['victims'])" "$d/calibration.json"; then
      echo "$tight" > "$log/sync-frozen-blocks"
      cp "$d/calibration.json" "$log/sync-frozen-plan.json"
      for arm in B C; do
        for blocks in "$tight" 3072; do run natural "$arm" --blocks "$blocks" "${extra[@]}" || continue; done
      done
      break
    fi
  done
elif [[ $stage == prefix-control ]]; then
  for extra_case in "depth C" "prefix-physical B" "prefix-physical C" "async-cancel B" "async-cancel C"; do
    read -r kind arm <<< "$extra_case"
    run "$kind" "$arm" || continue
  done
elif [[ $stage == tp1 ]]; then
  run_reference() (
    devices=$1
    local flags=()
    [[ $2 != eager ]] || flags=(--eager)
    for arm in D U A C; do run tp1 "$arm" --blocks 200 "${flags[@]}" || continue; done
  )
  # Independent numerical references. Each process owns a distinct reserved card.
  run_reference "${devices%%,*}" graph & graph_pid=$!
  run_reference "${devices##*,}" eager & eager_pid=$!
  wait "$graph_pid"
  wait "$eager_pid"
elif [[ $stage == compatibility ]]; then
  run width U
  run width A
  run prefix B
  run prefix C
  run async-cancel B
  run async-cancel C
elif [[ $stage == fail-stop ]]; then
  bash tools/fail-stop-3080.sh "$root" "$devices" "$model"
elif [[ $stage == history ]]; then
  run width C
  run forced A
  run forced C
  if [[ $tp = 4 ]]; then
    run cancel-free A
    run cancel-free C
    run cancel A --sync
    run cancel C --sync
  fi
else
  exit 2
fi
