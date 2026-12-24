"""Offline analysis. Requires the two portable ops tar.xz files plus review.tgz. Python 3.12 stdlib only."""
from pathlib import Path
import json,tarfile,csv,hashlib,re,sys,statistics
from collections import defaultdict,Counter
def delta(xs,q):
    v=sorted(xs);k=q*(len(v)-1);i=int(k)
    return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(k-i)
def union(xs):
    end=-1e9; total=0
    for a,b in sorted(xs):
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total
def export(filename,rows):
    with open(filename,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(arc,s):
    with arc.extractfile('./out/'+s) as f:return json.load(f)
def stats(arm,arc):
    p='diag-'+arm+'/'
    ev=read(arc,p+'clock-ops.json')['events']
    lo=next(x[2] for x in ev if x[0]=='commit')
    hi=[x[2] for x in ev if x[0]=='consume'][-1]
    collect=['allReduceConvMixKernel<2, 0, 1, 3, 288>','allReduceConvMixKernel<2, 1, 1, 3, 288>','allReduceConvMixKernel<2, 1, 3, 3, 288>','oneshotAllreduceFusionKernel']
    kernels={};meta=[]
    with tarfile.open('ops-'+arm+'.tar.xz','r|xz') as z:
        for item in z:
            if not item.name.endswith('.pt.trace.json'):continue
            with z.extractfile(item) as f:doc=json.load(f)
            rank=int(re.search(r'rank(\d+)\.',item.name)[1])
            offset=(doc['baseTimeNanoseconds']-lo)/1e3
            limit=(hi-lo)/1e3
            k=defaultdict(list)
            for x in doc['traceEvents']:
                if x.get('cat')!='kernel' or 'dur' not in x:continue
                a=x['ts']+offset;b=a+x['dur']
                if not 0<=a<limit:continue
                for name in collect:
                    if name in x['name']:
                        k[x['name']].append((a,b))
                        break
            kernels[rank]={name:sorted(vals) for name,vals in k.items()}
            del doc
    for name,expected in zip(collect,[6096,5080,1016,127]):
        select=[{k:n for k,n in kernels[i].items() if name in k and len(n)==expected} for i in (0,1)]
        if any(len(d)!=1 for d in select):
            print(arm,name,[(k[:120],len(x)) for k,x in kernels[0].items()], flush=True)
            raise ValueError("ambiguous or missing kernel instances")
        assert list(select[0])==list(select[1])
        u,v=[next(iter(d.values())) for d in select]
        assert len(u)==len(v)==expected
        assert all(b<=c for arr in (u,v) for (_,b),(c,_) in zip(arr,arr[1:]))
        assert all(b<=limit for arr in (u,v) for a,b in arr)
        dif=[a-c for (a,b),(c,d) in zip(u,v)]
        ends=[b-d for (a,b),(c,d) in zip(u,v)]
        meta.append(dict(build=arm,kind='GPU',phase='Decode',event=name,count_per_rank=len(u),
             rank0_union_ms=union(u)/1e3,rank1_union_ms=union(v)/1e3,both_union_ms=union(u+v)/1e3,
             rank0_later=sum(x>0 for x in dif),start_r0_minus_r1_p50_us=delta(dif,.5),start_r0_minus_r1_p95_us=delta(dif,.95),
             start_abs_p50_us=delta(list(map(abs,dif)),.5),end_abs_p50_us=delta(list(map(abs,ends)),.5),end_abs_p95_us=delta(list(map(abs,ends)),.95)))
    for mode in ('count','ops'):
        aa,bb=[read(arc,p+f'worker-{mode}-{i}.json') for i in (0,1)]
        assert [r['step'] for r in aa]==[r['step'] for r in bb]
        for stage in ('prelude','core','coda'):
            u,v=[[((x['start']-lo)/1e3,(x['end']-lo)/1e3) for x in source if x['step'][0]==stage and not x['step'][4]] for source in (aa,bb)]
            assert len(u)==len(v)==(381 if stage=='core' else 127)
            dif=[a-c for (a,b),(c,d) in zip(u,v)]
            ends=[b-d for (a,b),(c,d) in zip(u,v)]
            meta.append(dict(build=arm,kind='host-'+mode,phase='Decode',event=stage,count_per_rank=len(u),rank0_union_ms=union(u)/1e3,
                rank1_union_ms=union(v)/1e3,both_union_ms=union(u+v)/1e3,rank0_later=sum(x>0 for x in dif),start_r0_minus_r1_p50_us=delta(dif,.5),
                start_r0_minus_r1_p95_us=delta(dif,.95),start_abs_p50_us=delta(list(map(abs,dif)),.5),end_abs_p50_us=delta(list(map(abs,ends)),.5),
                end_abs_p95_us=delta(list(map(abs,ends)),.95)))
    return meta
if __name__=='__main__':
    with tarfile.open('review.tgz') as f:
        rows=[r for arm in 'AB' for r in stats(arm,f)]
    export('rank-skew.csv',rows)
