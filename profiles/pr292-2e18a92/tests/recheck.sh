#!/usr/bin/env bash
# Rebuild the comparisons from the archived windows and the raw HTTP streams.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
t=$(mktemp -d)
trap 'rm -rf -- "$t"' EXIT
if [[ -f SHA256SUMS.txt ]]; then sha256sum --quiet -c SHA256SUMS.txt; fi
bash tests/check-raw.sh
compare() {
    local grid="$1" pair="$2" src="$3" saved="$4"
    python -B tests/kit/summary292.py "$src" "$t/$grid" "$grid" "$pair"
    for table in medians directions sequence-pairs output-check; do
        cmp "$saved/$table.csv" "$t/$grid/$table.csv"
    done
}
p=h100/readback/reports
compare h100 X "$p/formal" "$p/main-summary"
compare gap X "$p/full" "$p/gap-summary"
compare main X 3080/main 3080/main/compare
compare missnew J 3080/missnew 3080/missnew/compare
python -B tests/kit/check_513.py . "$t/extra"
python -B tests/kit/progression.py . "$t/extra"
for f in experimental/*.csv; do cmp "$f" "$t/extra/$(basename "$f")"; done
python -B tests/verify.py
echo 'Raw windows, service medians, paired sequences, dispatch counts and the 513-token control agree.'
