"""Summarize controlled start-order diagnostics. The first run per order is excluded."""
from pathlib import Path
import json,sys,statistics as st
from collect import save,read
def run(base,out,names):
    out.mkdir(exist_ok=True,parents=True)
    rows=[];summary=[];pairs=[]
    for name in names:
        d=base/name/'queued'
        logs=read(d/'results.json')
        assert len(logs)==8
        for item in logs:rows.append(dict(job=name,**item))
        for order in ('short','long'):
            group=[x for x in logs if x['label']==order and not x['warm']]
            assert len(group)==3
            summary.append(dict(job=name,order=order,observations=len(group),arrival_matches=sum(x['matches_order'] for x in group),
              schedules=len(set(x['geometry'] for x in group)),
              **{key:st.median(x[key] for x in group) for key in ['median_ms','p95_ms','shorts_ms','tps','steps','mixed','reuse','calls']}))
    for a,b in zip(names,names[1:]):
        for x,y in zip((r for r in rows if r['job']==a),(r for r in rows if r['job']==b),strict=True):
            assert x['tag']==y['tag']
            sets=[read(base/k/'queued'/(x['tag']+'.json')) for k in (a,b)]
            seq=[{r['index']:r['ids'] for r in z['raw']} for z in sets]
            pairs.append(dict(before=a,after=b,order=x['label'],tag=x['tag'],warm=x['warm'],geometry_equal=x['geometry']==y['geometry'],
                         output_differences=sum(seq[0][i]!=seq[1][i] for i in seq[0]),inputs_before=x['calls'],inputs_after=y['calls'],
                         tps_before=x['tps'],tps_after=y['tps'],short_ttft_before=x['shorts_ms'],short_ttft_after=y['shorts_ms']))
    for k,arr in [('queue-observed',rows),('queue-summary',summary),('queue-pairs',pairs)]:save(out/(k+'.csv'),arr)
    print('order',[(x['job'],x['order'],x['arrival_matches'],x['schedules'],round(x['shorts_ms']),round(x['tps'],1),x['calls']) for x in summary])
    print('pair matches',sum(y['geometry_equal'] for y in pairs),'of',len(pairs),'output differences',sum(y['output_differences'] for y in pairs))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])

