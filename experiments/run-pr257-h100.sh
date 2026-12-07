#!/usr/bin/env bash
# Run on the dual-H100 Pod after restoring the existing runtime onto Container Disk.
set -euo pipefail
mode=${1:-run}
case "$mode" in run|--dry-run) ;; *) echo "Usage: bash $0 [--dry-run]" >&2; exit 2;; esac
[[ $# -le 1 ]] || exit 2
minutes=${TOTAL_MINUTES:-480}
[[ $minutes =~ ^[1-9][0-9]{0,5}$ ]] || { echo "TOTAL_MINUTES must be a positive integer" >&2; exit 2; }
case ${GRAPH_COST:-0} in 0|1) ;; *) echo "Use GRAPH_COST=0 or 1" >&2; exit 2;; esac
pin=723a1d349b0680e68ae5702268267ee36e24a64a
branch=experiment/rtx3080-phase-b-qualification
package=pr257-h100-tp2-qualification-v2.tar.gz
digest=3b62f90b280235fb535ee023ec48a93647faa03bde409bcccbc5ad64b92513d6
deadline=$((SECONDS + minutes * 60))
if [[ $mode == run ]]; then
  mountpoint -q /workspace || { echo "Mount the H100 Network Volume at /workspace first." >&2; exit 2; }
  [[ -x /opt/rlt-runtime/venv/bin/python && -f /opt/rlt-runtime/scripts/bootstrap.sh && -d /opt/rlt-runtime/models/inkling-mini-varloop ]] || {
    echo "Restore the verified H100 runtime and model with bootstrap-local.sh first." >&2; exit 2;
  }
  for path in /opt/rlt-runtime/{venv,models/inkling-mini-varloop}; do
    fs=$(findmnt -n -T "$(realpath "$path")" -o FSTYPE)
    case "$fs" in fuse*|nfs*|cifs) echo "Expected local storage for $path; found $fs" >&2; exit 2;; esac
  done
  nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv
  if command -v cuda-gdb >/dev/null; then cuda-gdb --version || true
  else echo "cuda-gdb missing; the fail-stop gate will be marked BLOCKED."; fi
fi
stage=$(mktemp -d /tmp/pr257-h100.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git -C "$stage" init -q
git -C "$stage" fetch -q --depth=1 https://github.com/NEMOyota/vllm-rlt.git "refs/heads/$branch" "$pin"
git -C "$stage" show "$pin:experiments/h100-tp2-qualification/download/$package" > "$stage/$package"
(cd "$stage" && printf '%s  %s\n' "$digest" "$package" | sha256sum -c - && tar -xzf "$package")
kit=$stage/h100-tp2-qualification
(cd "$kit" && sha256sum --quiet -c manifest/SHA256SUMS)
gates=(performance tp1 correctness lifecycle)
if [[ ${GRAPH_COST:-0} == 1 ]]; then gates+=(graph-cost); fi
gates+=(fail-stop)
if [[ $mode == --dry-run ]]; then
  for gate in "${gates[@]}"; do
    bash "$kit/scripts/qualify-tp2.sh" --dry-run --profile full --gate "$gate" |
      python3 -c 'import json,sys; p=json.load(sys.stdin); print(sys.argv[1], "starts", p["service_starts"], "performance windows", p["formal_or_smoke_windows"])' "$gate"
  done
  exit 0
fi
parent=/workspace/results/h100-tp2-qualification
mkdir -p "$parent"
batch=$(mktemp -d "$parent/session-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Session: $batch"
table=$batch/gates.tsv
printf 'gate\tstatus\trun\n' > "$table"
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" | tee -a "$table"; }
perf=''
rc=0
for gate in "${gates[@]}"; do
  extra=()
  if [[ $gate == fail-stop ]]; then
    if [[ -z $perf ]] || ! command -v cuda-gdb >/dev/null; then
      record "$gate" BLOCKED 'requires completed Full performance and cuda-gdb'
      rc=1; continue
    fi
    extra+=(--performance-run "$perf")
  fi
  remaining=$((deadline - SECONDS))
  if ((remaining <= 0)); then record "$gate" SKIP 'session time exhausted'; rc=1; continue; fi
  hours=$(awk -v t="$remaining" 'BEGIN {printf "%.10f",t/3600}')
  usd=$(awk -v t="$remaining" 'BEGIN {printf "%.10f",t/3600*8.79}')
  results=$batch/$gate
  echo "Starting $gate with $remaining seconds left"
  status=PASS
  if ! bash "$kit/scripts/qualify-tp2.sh" --gpus 0,1 --profile full --gate "$gate" \
      --hours "$hours" --hourly-rate 8.79 --max-usd "$usd" --results "$results" "${extra[@]}" \
      2>&1 | tee "$batch/$gate.log"; then
    status=FAIL
  fi
  shopt -s nullglob
  plans=("$results"/*/plan.json)
  run=''
  if (( ${#plans[@]} == 1 )); then run=${plans[0]%/plan.json}; else status=FAIL; fi
  if [[ $gate == performance && $status == PASS ]]; then
    if python3 - "$run/performance-summary.json" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
waves = {"mixed8", "azure8", "azure16", "azure32", "azure64",
         "dynamic16", "dynamic32", "dynamic64", "dynamic128"}
cells = {(r["budget"], r["wave"]) for r in rows}
if (len(rows) != 18 or cells != {(b,w) for b in ("memory","fixed") for w in waves}
    or any(r["rounds"] != dict.fromkeys("ABCD", 3) or r["protocol"] != "independent startup" for r in rows)):
    sys.exit("Incomplete independent Full performance matrix")
PY
    then perf=$run; else status=FAIL; fi
  fi
  record "$gate" "$status" "${run:--}"
  if [[ $status != PASS ]]; then rc=1; fi
done
echo "Gate summary: $table"
exit "$rc"
