set -euo pipefail
test "$(cat fixed-finish.exit)" = 0
test "$(cat reservation-tp2.BXvmgG/restore.rc)" = 0
python3 report.py "$PWD" reports
python3 jit-events.py "$PWD" reports
python3 finalize.py reports
python3 scope.py reports
cp fixed-finish.exit reports/fixed-final.exit
cp reservation-tp2.BXvmgG/restored-32777.json reports/restored-32777.json
cp reservation-tp2.BXvmgG/restore.rc reports/service-restore.rc
cp qualification3.exit reports/original-queue-interrupted.exit
rm -f reports/service-qualification.exit
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
m=[]
for base in ('stage/runs','runs','serving','out'):
 for p in sorted(Path(base).rglob('*')):
  if p.is_symlink() or not p.is_file() or 'tools' in p.parts or '__pycache__' in p.parts:continue
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  m.append(dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest()))
Path('reports/RAW-INVENTORY.json').write_text(json.dumps(m,indent=2))
PY
tar czf BI-CONTROLLER-FIXED-FINAL.tgz reports out/*.json stage-?.json free-?.json long-state-comparison.json serving/fixed-C1-0/controller-widths.json
sha256sum BI-CONTROLLER-FIXED-FINAL.tgz >BI-CONTROLLER-FIXED-FINAL.tgz.sha256
