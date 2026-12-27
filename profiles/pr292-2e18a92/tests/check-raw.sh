#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
t=$(mktemp -d "${TMPDIR:-/tmp}"/verify-raw-292-XXXXXX)
trap 'rm -rf -- "$t"' EXIT
mkdir -p "$t/3080" "$t/h100" "$t/cohort"
for dev in 3080 h100;do
 tar xzf "$dev/http-$dev.tgz" -C "$t/$dev"
 (cd "$t/$dev";sha256sum --quiet -c FORMAL-SHA256SUMS)
 python -B tests/kit/requests_audit.py "$t/$dev/out" "$t/$dev/http"
 if [[ $dev == 3080 ]]; then f=3080/http;else f=h100/readback/reports/http;fi
 diff -r "$f" "$t/$dev/http"
done
tar xzf h100/cohort.tgz -C "$t/cohort"
(cd "$t/cohort";sha256sum --quiet -c COHORT-SHA256SUMS;sha256sum --quiet -c bundle.sha256)
python -B "$t/cohort/interpret.py"
python -B tests/kit/cohort_check.py "$t/cohort"
python -B tests/kit/log_context.py "$t/cohort/out" "$t/cohort/reports"
diff -r h100/supplemental/reports "$t/cohort/reports"
python -B tests/kit/early_intervals.py h100 "$t/early"
cmp h100/early/waves.csv "$t/early/waves.csv"
cmp h100/early/groups.csv "$t/early/groups.csv"
echo "Every raw formal HTTP archive and supplemental diagnostic verified"
