"""Record each actual launch, even a refused geometry or a dependency failure."""
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
accepted=json.loads((root/'analysis/qualified-attempts.json').read_text())['accepted']
result=[]
for parent in [root,root/'upstream-704326a']:
 for case in sorted((parent/'runs').glob('*/*')):
    if not case.is_dir():continue
    d=case/'data';p=case/'client-status.json';ledger=json.loads(p.read_text()) if p.exists() else {}
    t=d/'timeline-0.json';s=json.loads(t.read_text())['timeline'][-1] if t.exists() else None
    result.append(dict(id=case.name,source='704326a' if parent!=root else '8388958',accepted_arm=accepted.get(case.name,{}).get('arm'),client=ledger,observed_boundary=s,preemptions=len((d/'natural-preempt.jsonl').read_text().splitlines()) if (d/'natural-preempt.jsonl').exists() else 0,worker_errors=[dict(file=f.name,detail=f.read_text()[:2500]) for f in sorted(d.glob('error-*.txt'))],raw_directory=str(case)))
(root/'analysis/all-attempts.json').write_text(json.dumps(result,indent=2))
