#!/bin/bash
# Reproduce the shortened W campaign on an existing pair of H100s.
# This script does not allocate GPUs, stop instances, or submit anything to GitHub.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$PWD
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
sha256sum -c KITS.sha256
mode=$1
label=${2:-dry}
[[ "$label" =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]]
case "$mode" in
  check)
    cache=$(mktemp -d)
    trap 'if [[ -n "$cache" && -d "$cache" ]];then rm -rf -- "$cache";fi' EXIT ;;
  run)
    [[ "$root" == /opt/* && "$label" != dry && "$#" == 2 ]]
    test -r /workspace/scripts/h100-volume-kit/bootstrap-local.sh
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    test "$(nvidia-smi -L |grep -c 'H100')" = 2
    for phase in w2 one final diag life;do
      test ! -e "/workspace/results/pd261-w-$label-$phase"
      test ! -e "/opt/pd261-w-data-$label-$phase"
    done
    cache=/opt/pd261-launch-"$label"
    mkdir "$cache" ;;
  *) printf '%s\n' 'Use bash qualified-run.sh check or bash qualified-run.sh run UNIQUE-ID' >&2; exit 2;;
esac
for phase in w2 one final diag life;do
  dir="$cache/$phase-kit"; mkdir "$dir"
  tar xzf "$phase.tgz" -C "$dir"
  (cd "$dir"; sha256sum --quiet -c SHA256SUMS)
done
if [[ $mode == check ]];then
  PYTHONPATH="$root/../post" python3 -B - "$cache" <<'PY'
import sys
from pathlib import Path
from reconcile import SET_ORDER, session_check,scope_keys,read
d=Path(sys.argv[1])
kits={k:d/(k+"-kit") for k in SET_ORDER}
main=session_check(kits["w2"],kits,d,True)
sys.path.insert(0,str(kits["w2"]/"scripts"))
from plan import get_plans, digest
p=get_plans()
seen=set()
counts=windows=requests=warmups=0
for tag,arms in SET_ORDER.items():
    m=read(kits[tag]/"matrix.json")
    for a in arms:
        ks=scope_keys(tag,a,main["formal"][a],True)
        assert ks==m["formal"][a]
        for k in ks:
            assert main["plans"][k]["hash"]==digest(p[k])
            assert (a,k) not in seen
            seen.add((a,k))
            requests+=len(p[k]["requests"])
            windows+=1
            if k.startswith("W"):
                counts+=1
                warmups+=len(p["warm-"+k.rsplit("-",1)[0]]["requests"])
        print(tag,a,len(ks))
assert (windows,requests,counts,warmups)==(280,16190,210,1680)
print("PASS sealed kits, 210 W windows, 70 controls, 16190 timed requests, 1680 W warmups")
PY
  for phase in w2 one final diag life; do
    (cd "$cache/$phase-kit"; python3 -B scripts/launch.py --dry-run)
  done
  exit
fi
# No additional performance branches. Always specify the arm list.
args=()
for phase in w2 one final diag life;do
  case "$phase" in
    w2) arms=(G);;
    one) arms=(A F S H);;
    final) arms=(H S F A G);;
    diag) arms=(auditG auditA auditF auditS auditH);;
    life) arms=(lifecycle);;
  esac
  (cd "$cache/$phase-kit"; bash run.sh "$label-$phase" "${args[@]}" --arms "${arms[@]}")
  v="/workspace/results/pd261-w-$label-$phase"
  test "$(cat "$v/exit.rc")" = 0
  test ! -s "$v/processes.txt"
  (cd "$v/parts";sha256sum -c SHA256SUMS)
  args=(--resume-ssd)
done
