#!/usr/bin/env bash
set -eu
r=$1;cd "$r"
[[ $(cat follow.exit) == 0 ]]
python3 summarize.py "$r" reports
python3 serving_summary.py "$r" reports
python3 verify_plans.py "$r"
python3 final_report.py "$r" reports
python3 - <<'PY'
import csv,json
from pathlib import Path
r=Path('reports')
w=list(csv.DictReader((r/'serving-performance.csv').open()))
assert len(w)==440 and sum(int(x['rep'])>=0 for x in w)==330
assert len(list(csv.DictReader((r/'serving-comparison.csv').open())))==22
res=json.loads((r/'serving-resources.json').read_text())
assert len(res)==20 and all(x['diag_decode_calls'] for x in res)
PY
python3 - <<'PYTHON'
from pathlib import Path
for p in Path('reports').glob('*.csv'):
    p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
PYTHON
cp long-state-comparison.json free-0.json free-1.json reports/
python3 archive.py "$r"
(cd reports && sha256sum -c SHA256SUMS >/dev/null)
tar czf EXP-BMM-REPORTS.tgz -C reports .
