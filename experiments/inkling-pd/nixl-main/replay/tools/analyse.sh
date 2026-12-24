#!/bin/bash
# Offline only. No API calls or GPU startup. Input from read_parts.py, or the private raw mirror.
set -euo pipefail
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
pkg="$(cd "$(dirname "$0")/.." && pwd)"
root=$(realpath "$1")
label=$2
path=$(realpath -m "$3")
mode=$4
[[ "$label" =~ ^[a-z0-9-]+$ ]]
[[ "$mode" == archived || "$mode" == replay ]]
mkdir "$path"
mkdir -p "$path"/{summary,charts,profiles,traces}
s="$path/summary"
post="$pkg/post"
args=()
[[ $mode == replay ]] && args=(--replay)
python3 -B "$post/reconcile.py" "$root" "$label" "$s" --complete "${args[@]}"
python3 -B "$post/insights.py" "$s"
python3 -B "$post/paired.py" "$s"
python3 -B "$post/components.py" "$s"
python3 -B "$post/incident.py" "$root" "$label" "$s"
python3 -B "$post/tail.py" "$root" "$label" "$s"
python3 -B "$post/wplot.py" "$s" "$path/charts"
python3 -B "$post/latency_ledger.py" "$s" "$path/charts"
if [[ ${5:-} == perf ]]; then exit 0; fi
diag="$root/$label-diag/unpacked/runs"
if [[ -d "$root/$label-diag2/unpacked/runs" ]];then
    cmp "$root/diag-kit/SHA256SUMS" "$root/diag2-kit/SHA256SUMS"
    mkdir "$path/diagnostic-views"
    for a in G A F S H;do
        src="$diag/audit$a"
        if [[ $a == F || $a == S || $a == H ]];then
            src="$root/$label-diag2/unpacked/runs/audit$a"
        fi
        test -s "$src/complete.json" && test ! -e "$src/failure.txt" || exit 1
        ln -s "$src" "$path/diagnostic-views/audit$a"
    done
    diag="$path/diagnostic-views"
fi
python3 -B "$post/audits.py" "$diag" "$s/guards"
python3 -B "$post/frontier.py" "$diag" "$s/guards"
python3 -B "$post/layout_cost.py" "$s" "$s/guards" "$pkg/validation/first-G-layout.json"
python3 -B "$post/pages.py" "$s" "$path/charts"
life_dir="$root/$label-life/unpacked/runs/lifecycle"
if [[ -d "$root/$label-life2/unpacked/runs/lifecycle" ]];then
    life_dir="$root/$label-life2/unpacked/runs/lifecycle"
fi
test -s "$life_dir/complete.json"
python3 -B "$post/leases.py" "$life_dir" "$s/lifetime" "$root/w2-kit"
for a in G A F S H;do
  python3 -B "$post/trace_reduce.py" "$diag/audit$a" "$path/traces"
done
python3 -B "$post/draw_profiles.py" "$path/traces" "$path/profiles"
python3 -B "$post/dashboard.py" "$s" "$path/profiles" "$path/DASHBOARD.html"
