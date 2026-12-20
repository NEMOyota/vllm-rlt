import csv, statistics, sys
from pathlib import Path
from analyze import table
loc=Path(sys.argv[1])
def rows(f):
    with (loc/(f+'.csv')).open() as fp:return list(csv.DictReader(fp))
paired=[]
overview=[]
for w in ['W1','W3']:
    m={a:next(x for x in rows('medians') if x['work']==w and x['arm']==a) for a in ['F','G2']}
    for metric in ['output_throughput','ttft50','ttft95','tpot50','tpot95','itl95','e2el95']:
        rounds={a:[float(x[metric]) for x in rows('unprofiled') if x['work']==w and x['arm']==a] for a in m}
        f,g=[float(x[metric]) for x in m.values()]
        overview.append(dict(work=w,metric=metric,F=f,G2=g,delta=g-f,relative_change_pct=100*(g/f-1),
                F_min=min(rounds['F']),F_max=max(rounds['F']),G2_min=min(rounds['G2']),G2_max=max(rounds['G2']),
                improved_same_round=sum((b-a)*(1 if metric=='output_throughput' else -1)>0 for a,b in zip(*rounds.values()))))
    data={(x['rep'],x['idx'],x['arm']):x for x in rows('client') if x['work']==w}
    for rep,idx,a in sorted(data):
        if a!='F':continue
        f=data[(rep,idx,'F')]
        g=data[(rep,idx,'G2')]
        valid=f['split_ok']==g['split_ok']=='True'
        r=dict(work=w,rep=rep,idx=idx,matched=valid,output_identical=f['generated_text_sha256']==g['generated_text_sha256'])
        for k in ['first_gap_ms','tail_per_interval_ms','ttft_ms','e2e_ms']:
            r['delta_'+k]=float(g[k])-float(f[k]) if valid or k in ('ttft_ms','e2e_ms') else None
        paired.append(r)
table(loc/'pairs.csv',paired)
table(loc/'comparison.csv',overview)
assert len(paired)==48
for w in ['W1','W3']:
    d=[x for x in paired if x['work']==w and x['matched']]
    for metric in ['first_gap_ms','tail_per_interval_ms','ttft_ms','e2e_ms']:
        v=[x['delta_'+metric] for x in d]
        print(w,metric,len(v),sum(x<0 for x in v),'median delta',round(statistics.median(v),4))
