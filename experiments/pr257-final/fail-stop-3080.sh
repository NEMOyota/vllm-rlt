#!/usr/bin/env bash
# Run only once TP2 devices are reserved and idle. Inside the private PID namespace,
# cuda-gdb attaches only to a process launched by the experiment's own executor.
set -euo pipefail
root=${1:?run root}
devices=${2:?two reserved devices}
model=${3:?local model}
internal=$(python3 - "$devices" <<'PYDEV'
import sys
d=sys.argv[1].split(',')
assert len(d) in (2,4) and all(i.isdecimal() for i in d) and len(set(d))==len(d)
print(','.join(map(str,range(len(d)))))
PYDEV
)
fault_rank=${internal##*,}
tp=$((fault_rank+1))
out=$(mktemp -d "$root/fail-stop.XXXXXX")
name=q257-fault-${out##*.}
mkdir "$out/scripts"
printf '#!/bin/sh\nexec /opt/inkling-venv/bin/vllm-rlt "$@"\n' >"$out/scripts/vllm-rlt"
chmod +x "$out/scripts/vllm-rlt"
cat >"$out/job.json" <<JSON
{"job":{"gate":"fail-stop","arm":"C","budget":"memory","tp":$tp},"options":{"gpus":"$internal","startup_timeout":660,"test_timeout":240,"roomy_blocks":12288,"roomy_bytes":16000000000}}
JSON
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=20 2000 docker run --name "$name" --gpus "\"device=$devices\"" \
 --cap-add SYS_PTRACE --shm-size=8g --network none \
 -e QUAL_FAULT_RANK="$fault_rank" -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=1 \
 -v "${FAULT_KIT:-$root/tools/experiments/h100-tp2-qualification}:/kit:ro" -v "$root/src:/opt/rlt-runtime/repos/rlt-tp-padding:ro" \
 -v "$model:/opt/rlt-runtime/models/inkling-mini-varloop:ro" -v "$out/scripts:/opt/rlt-runtime/scripts:ro" \
 -v "$root/kernel-cache/flashinfer:/root/.cache/flashinfer" -v "$root/kernel-cache/.humming:/root/.humming" \
 -v "$out:/evidence" --entrypoint python inkling-plugin:phase-b-53dstg /kit/runner.py --child /evidence >"$out/supervisor.log" 2>&1
