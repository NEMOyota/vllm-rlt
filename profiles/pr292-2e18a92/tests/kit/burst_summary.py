"""Check row splits against first-dispatch size, N steps and output history."""
from pathlib import Path
import csv,statistics as st,collections,sys
from collect import read,save
def run(base,out,names):
    out.mkdir(exist_ok=True,parents=True)
    data=[];groups=collections.defaultdict(list);pairs=[];summary=[];refs={}
    for name in names:
        p=base/name/'burst'
        if not (p/'results.json').is_file():continue
        records=read(p/'results.json')
        assert len(records)==21
        for r in records:
            seq=r.pop('physical')
            assert len(seq)==r['steps']
            arr=read(p/(r['tag']+'.json'))['raw']
            toks=[x['ids'] for x in sorted(arr,key=lambda x:x['index'])]
            assert len(toks)==8 and all(len(x)==48 for x in toks)
            ref=refs.setdefault('first',toks)
            diffs=sum(a!=b for a,b in zip(toks,ref))
            w=[s for s in seq if s[0]=='prelude']
            data.append(dict(job=name,**r,preludes=len(w),first_shapes=w[:3],different_vs_first=diffs))
            if not r['warm']:
                groups[name,r['mode'],r['steps'],r['mixed']].append(data[-1])
    for (name,mode,n,m),rs in groups.items():
        summary.append(dict(job=name,mode=mode,steps=n,mixed=m,samples=len(rs),first_rows=sorted({r['cols'] for r in rs}),
            **{k:st.median(r[k] for r in rs) for k in ['seconds','tps','ttft','ttft95','interior','reuse','calls']},
            mismatches=sum(r['different_vs_first'] for r in rs)))
    for before,after in zip(names,names[1:]):
        for a,b in zip((r for r in data if r['job']==before),(r for r in data if r['job']==after)):
            assert a['tag']==b['tag']
            pairs.append(dict(before=before,after=after,mode=a['mode'],tag=a['tag'],warm=a['warm'],matched=a['geometry']==b['geometry'],
                              steps_before=a['steps'],steps_after=b['steps'],tps_before=a['tps'],tps_after=b['tps'],
                              before_ttft=a['ttft'],after_ttft=b['ttft'],equal_to_first=not(a['different_vs_first'] or b['different_vs_first'])))
    for label,rs in [('detail',data),('compare',pairs),('summary',summary)]:save(out/('bursts-'+label+'.csv'),rs)
    print('Runs',len(data),'differences',sum(r['different_vs_first'] for r in data))
    for x in summary:print(x['job'],x['mode'],x['samples'],x['steps'],x['mixed'],round(x['tps'],2),round(x['ttft'],2),round(x['interior'],3))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])

