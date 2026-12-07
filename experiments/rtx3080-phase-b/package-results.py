"""Package recorded raw evidence and reproducible sources, omitting only build caches and generated archives."""
from pathlib import Path
import hashlib,tarfile
root=Path('.')
arms=[p for p in root.iterdir() if p.is_dir() and (p.name.startswith(('t2','t4','reference-fixed-tp','rank-control-','pair01-t2','pair01-reference')))]
standalone={p for p in root.iterdir() if p.is_file() and p.suffix in ('.py','.sh','.md','.csv','.txt','.json','.log','.mbox','.patch','.bundle','.sha256')}
standalone.discard(Path('archive.sha256'))
standalone.discard(Path('review-kit.sha256'))
standalone.discard(Path('finalizer.log'))
standalone|={p for p in map(Path,('Dockerfile','phase-a-source.tgz','plugin-source.tgz','plugin.tgz','h100-kit.tar.gz')) if p.exists()}
standalone.update(p for p in map(Path,('startup.tgz','timing.tgz','qualprobes.tgz','witnesses.tgz','extra-measurements.tgz','reference-harness.tgz','rng-harness.tgz','native-cost-harness.tgz','preemption-controls.tgz','coda-cost-fix.tgz','controlled-preempt.tgz','retry-lifecycle.tgz')) if p.exists())
entries=sorted(standalone | {f for arm in arms for f in arm.iterdir() if f.is_file() and f.suffix not in ('.tgz',)})
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as r:
        for block in iter(lambda:r.read(2**20),b''):h.update(block)
    return h.hexdigest()
Path('RAW-MANIFEST.tsv').write_text('sha256\tbytes\tpath\n'+''.join(f'{sha(f)}\t{f.stat().st_size}\t{f}\n' for f in entries))
with tarfile.open('phase-b-results.tar.gz','w:gz',compresslevel=5) as tar:
    for f in [*entries,Path('RAW-MANIFEST.tsv')]:tar.add(f,arcname=str(f))
Path('archive.sha256').write_text(sha(Path('phase-b-results.tar.gz'))+'  phase-b-results.tar.gz\n')
review_names=('REPORT.md','REVIEW.md','CORRECTNESS.md','PERFORMANCE.md','GRAPH-COST.md','GRAPH-COST-DATABASE.json','REPRODUCE.md','H100-PLAN.md','h100-kit.tar.gz','phase-b.patch','series.mbox','feature.bundle','tp-padding-cumulative.patch','commit.txt','performance-rounds.csv','correctness-index.json','matched-history-index.json','acceptance.json','rank2.log','rank4.log','runtime-qa.log','verified-unit.log','RAW-MANIFEST.tsv','archive.sha256','trace-origin.md','run-idle.sh','finish-report.sh')
with tarfile.open('phase-b-review-kit.tar.gz','w:gz',compresslevel=6) as tar:
    reproducible_files={f.name for f in standalone if f.suffix in ('.py','.sh')} | {'Dockerfile','plugin.tgz','phase-a-source.tgz','inputs.json','azure-first.csv'}
    for name in sorted(set(review_names) | reproducible_files):
        f=Path(name)
        if f.exists():tar.add(f,arcname=name)
Path('review-kit.sha256').write_text(sha(Path('phase-b-review-kit.tar.gz'))+'  phase-b-review-kit.tar.gz\n')
