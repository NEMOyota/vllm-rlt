from pathlib import Path
import tarfile,hashlib,csv,json
manifest={r['path']:r for r in csv.DictReader(open('RAW-MANIFEST.tsv'),delimiter='\t')}
got=set()
with tarfile.open('phase-b-results.tar.gz','r|gz') as t:
 for f in t:
  if f.name=='RAW-MANIFEST.tsv':continue
  h=hashlib.sha256();src=t.extractfile(f)
  while b:=src.read(2**20):h.update(b)
  assert h.hexdigest()==manifest[f.name]['sha256'],f.name
  got.add(f.name)
assert got==set(manifest)
with tarfile.open('phase-b-review-kit.tar.gz') as t:
 for n in ('REPORT.md','REVIEW.md','CORRECTNESS.md','PERFORMANCE.md','GRAPH-COST.md','GRAPH-COST-DATABASE.json','H100-PLAN.md','series.mbox','phase-b.patch','run-idle.sh'):
  assert t.extractfile(n).read(1)
 assert t.extractfile('acceptance.json').read()==Path('acceptance.json').read_bytes()
print('verified',len(got),'raw files and review kit')
