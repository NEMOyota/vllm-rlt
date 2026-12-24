#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
here=$PWD
if [[ ${1:-} == --dry-run ]];then
    sha256sum --quiet -c SHA256SUMS
    exec python3 -B scripts/offline.py
fi
id=${1:?need a unique run label}
shift
[[ "$id" =~ ^[a-z0-9-]+$ && "$here" == /opt/* && -r /workspace/scripts/h100-volume-kit/bootstrap-local.sh ]]
out="/opt/pd261-w-data-$id"
vol="/workspace/results/pd261-w-$id"
test ! -e "$out"
test ! -e "$vol"
mkdir "$out" "$vol"
export PD_STORAGE="$vol"
date -u +%s >"$out/start.unix"
snapshot(){
    rc=$?
    trap - EXIT
    cd "$out"
    echo "$rc" >exit.rc
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv >gpu-end.csv || true
    nvidia-smi --query-compute-apps=pid --format=csv,noheader >processes.txt || true
    date -u +%s >end.unix
    cd "$here"
    for x in "$out"/runs/*/;do
        if [[ -d "$x" ]];then bash pack.sh "$out" "$vol" "$(basename "$x")";fi
    done
    bash pack.sh "$out" "$vol" close
    cp "$out"/{exit.rc,gpu-end.csv,processes.txt} "$vol/"
    cd "$vol/parts"
    cat -- *.tgz.sha256 >SHA256SUMS
    sha256sum -c SHA256SUMS >../verified.txt
    sync
    echo "VOLUME VERIFIED $vol rc=$rc"
    echo "$rc" > "$here/$id.done"
    exit "$rc"
}
trap snapshot EXIT
sha256sum --quiet -c SHA256SUMS
tar -czf "$out/kit.tgz" --exclude=__pycache__ scripts vllm_rlt meta inputs plans NOTICE LICENSE logging.json model.sha256 vllm-source.sha256 REVISION TREE SHA256SUMS run.sh pack.sh matrix.json PROTOCOL.md
bash pack.sh "$out" "$vol" base
{ df -h /opt /workspace; findmnt -no TARGET,FSTYPE /workspace || true; nvidia-smi -L; nvidia-smi topo -m; } |sed -E '/\/workspace.*(access_key|secret|token=)/d' >"$out/storage.log"
if [[ ${1:-} != --resume-ssd ]]; then
    bash /workspace/scripts/h100-volume-kit/bootstrap-local.sh --volume /workspace --release inkling-h100-v1 --expect b8847e496c9e2099738f6c037168b024a6bcaeab8ef9b13cd7f02e982155b75d >"$out/restore.log" 2>&1
else
    shift
    test -f /opt/rlt-runtime/scripts/bootstrap.sh
    echo "Reuse verified SSD environment" >"$out/restore.log"
fi
date -u +%s >"$out/ssd.unix"
echo "SSD ready"
source /opt/rlt-runtime/scripts/bootstrap.sh
cd "$here"
export PYTHONDONTWRITEBYTECODE=1 TZ=UTC NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
unset PYTHONPATH PYTHONOPTIMIZE
py=/opt/rlt-runtime/venv/bin/python
"$py" -uB scripts/launch.py --out "$out/runs" "$@" 2>&1 |tee "$out/session.log"
