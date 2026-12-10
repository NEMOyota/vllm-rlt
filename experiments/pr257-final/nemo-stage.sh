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
if [[ $tp == 2 && $stage == calibration ]]; then names=("$native"); devices=0,1; fi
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
if [[ $stage == calibration ]]; then
  for n in 100 80 64; do
    run natural C --blocks "$n"
    d=$(ls -td "$root"/runs/natural-tp"$tp"-C-async-"$n"/* | head -1)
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
          run natural "$arm" --blocks "$n" "${flags[@]}"
          run natural "$arm" --blocks 3072 "${flags[@]}"
        done
      done
      break
    fi
  done
elif [[ $stage == compatibility ]]; then
  run width U
  run width A
  run prefix B
  run prefix C
  run async-cancel B
  run async-cancel C
elif [[ $stage == fail-stop ]]; then
  [[ $tp == 2 ]]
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
