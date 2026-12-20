"""Build two-rank Chrome trace extracts from the preserved Kineto records."""
import collections
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
import tarfile

if len(sys.argv) not in (3, 4):
    raise SystemExit("Usage: extract.py RUNS ANALYSIS_DIR [RAW_TAR_GZ]")
runs, dest = map(Path,sys.argv[1:3])
cases = {}
for audit in sorted(runs.glob("audit-*")):
    arm = audit.name.removeprefix("audit-")
    for w in ("W1","W3"):
        for m in ("ops","full"):
            folder = audit/(w+m)
            for r in json.loads((folder/"passed.json").read_bytes())["ranks"]:
                name = (folder/r["file"]).relative_to(runs.parent).as_posix()
                cases[name] = dict(work=w, arm=arm, mode=m, rank=r["rank"], markers=r["markers"], file=name)
assert len(cases)==16
handoff = {(r['work'],r['arm'],r['mode'],int(r['rank'])):r for r in csv.DictReader((dest/'handoff.csv').open())}
outputs = collections.defaultdict(list)
counts = []
names = ('Final Prefill Coda','First Decode Prelude','First Decode Core 0')
zero = 50000.0

def analyze(blob, ref):
    w,a,m,rank = ref['work'],ref['arm'],ref['mode'],int(ref['rank'])
    r = handoff[w,a,m,rank]
    path = runs.parent/Path(ref['file']).parent
    clock = json.loads((path/'clock.json').read_bytes())['events']
    n = json.loads((path/'passed.json').read_bytes())['first_decode']
    evs = {k:[q for q in clock if q[0]==k] for k in ('mp_submit','consume','schedule','commit')}
    t0 = evs['consume'][n-1][1]
    pid = 1 if a=='F' else 2
    out = outputs[w,m]
    def label(tid, s):
        out.append(dict(ph='M',name='thread_name',pid=pid,tid=tid,args={'name':s}))
    def bar(tid, s, cat, start, duration, **extra):
        assert start+zero>=0 and duration>=0
        out.append(dict(ph='X',pid=pid,tid=tid,cat=cat,name=s,ts=round(start+zero,4),dur=round(duration,4),args=extra))
    if rank==0:
        out.append(dict(ph='M',name='process_name',pid=pid,tid=0,args={'name':a+' / '+w+' / '+m}))
        for tid,k in enumerate(('schedule','mp_submit','consume','commit'),1):
            label(tid,k)
            spans = evs[k][n-1:n+2] if k!='commit' else evs[k][:1]
            for j,(_,x,y,_,_) in enumerate(spans):
                s = names[j] if k!='commit' else 'First token commit'
                bar(tid,s,'engine',(x-t0)/1000,(y-x)/1000)
    with gzip.open(io.BytesIO(blob)) as raw:
        trace = json.load(raw)
    shift = (trace['baseTimeNanoseconds']-t0)/1000
    ev = trace.pop('traceEvents')
    marks=sorted([q for q in ev if q.get('ph')=='X' and q.get('cat')=='user_annotation' and q['name'].startswith('pr4/')],key=lambda x:x['ts'])
    assert len(marks)==int(ref['markers'])
    mark=marks[n-1:n+2]
    owner={}
    tid=10*(rank+1)
    for i,track in enumerate(('Worker','CUDA Graph launch','CUDA sync','GPU kernels','GPU copies and memset')):
        label(tid+i,'Rank '+str(rank)+' · '+track)
    for j,v in enumerate(mark):
        bar(tid,names[j],'worker',v['ts']+shift,v['dur'])
    for q in ev:
        if q.get('ph')!='X' or q.get('cat') not in ('cuda_runtime','cuda_driver'):continue
        ts=q['ts']
        for j,v in enumerate(mark):
            if v['ts']<=ts<v['ts']+v['dur'] and q['tid']==v['tid']:
                cid=q.get('args',{}).get('correlation')
                if cid is not None:owner[cid]=(j,q['name']=='cudaGraphLaunch')
                if q['name']=='cudaGraphLaunch':
                    bar(tid+1,names[j],'runtime',ts+shift,q['dur'])
        if 'Synchronize' in q['name'] and mark[0]['ts']<=ts<mark[-1]['ts']+mark[-1]['dur']:
            bar(tid+2,q['name'],'sync',ts+shift,q['dur'])
    times = collections.defaultdict(list)
    for q in ev:
        cat=q.get('cat')
        if cat not in ('kernel','gpu_memcpy','gpu_memset') or q.get('ph')!='X':continue
        link=owner.get(q['args'].get('correlation'))
        if link is None:continue
        j,graph=link
        ts=q['ts']+shift
        k=cat=='kernel'
        bar(tid+(3 if k else 4),q['name'],cat,ts,q['dur'],stage=names[j],graph=graph)
        if k:times[j].append((ts,q['dur'],graph))
    for j,key in enumerate(['coda','prelude','core0']):
        nker=len(times[j])
        assert nker==int(r[key+'_kernel_events'])
        assert sum(v for _,_,v in times[j])==int(r[key+'_linked_graph_kernels'])
        assert abs(min(v for v,_,_ in times[j])-float(r[key+'_first_kernel_us']))<0.01
        assert abs(max(v+d for v,d,_ in times[j])-float(r[key+'_last_kernel_end_us']))<0.01
    counts.append([w,a,m,rank,len(ev),sum(len(t) for t in times.values())])
    print(counts[-1],flush=True)

if len(sys.argv)==4:
    manifest = {r["file"]:r["sha256"] for r in csv.DictReader((dest/"traces.csv").open())}
    with tarfile.open(sys.argv[3],"r|gz") as tar:
        for item in tar:
            k=item.name.removeprefix("./")
            if k not in cases:continue
            b=tar.extractfile(item).read()
            assert hashlib.sha256(b).hexdigest()==manifest[k]
            analyze(b,cases[k])
else:
    for k,ref in cases.items():
        analyze((runs.parent/k).read_bytes(),ref)
assert len(set((w,a,m,r) for w,a,m,r,_,_ in counts))==16
for (w,m),rows in outputs.items():
    data=json.dumps(dict(traceEvents=rows,displayTimeUnit='ms'),separators=(',',':'),ensure_ascii=False).encode()
    (dest/f'{w}-{m}-transition.json.gz').write_bytes(gzip.compress(data,mtime=0))
