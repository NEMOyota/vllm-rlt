"""Offline medians, paired windows and sequence differences, never select on outcome."""
import csv,json,sys,collections,statistics as st
from pathlib import Path
from collect import read,save
metrics=['output_tps','ttft_p50_ms','ttft_p95_ms','tpot_p50_ms','tpot_p95_ms','itl_p95_ms','itl_p99_ms','e2e_p50_ms','e2e_p95_ms','first_gap_p95_ms','follower_ttft_p50_ms','follower_ttft_p95_ms','leader_max_gap_ms','leader_itl_p95_ms']
def compare(src,pairs,dest,phase='formal'):
    dest.mkdir(exist_ok=True,parents=True)
    rec=list(csv.DictReader(open(src/'windows.csv')))
    rows={(r['job'],r['work'],r['stage']):r for r in rec if r['test']==phase}
    assert len(rows)==sum(1 for r in rec if r['test']==phase)
    ids=read(src/'ids.json')
    diff=[];agg=[];forks=[];per=[];detailed=[];summ=[]
    for left,right in pairs:
        if left not in ids or right not in ids:continue
        index=sorted((k,s) for j,k,s in rows if j==left and (right,k,s) in rows)
        for k in sorted(set(k for k,s in index)):
            paired=[]
            for key,s in index:
                if k!=key:continue
                l,r=[rows[j,k,s] for j in (left,right)]
                assert l['hash']==r['hash'] and l['grid']==r['grid'] and l['arch']==r['arch'],(left,right,k,s)
                u,v=[ids[j][k+'@'+s]['ids'] for j in (left,right)]
                assert len(u)==len(v)
                start=dict(left=left,right=right,work=k,window=s)
                z=dict(**start,n=len(u),same=0,different=0,errors=0)
                for i,(a,b) in enumerate(zip(u,v)):
                    if a is None or b is None or len(a)!=len(b):
                        z['errors']+=1
                        continue
                    if a==b:z['same']+=1;continue
                    t=next(t for t in range(len(a)) if a[t]!=b[t])
                    z['different']+=1
                    forks.append(dict(**start,request=i,first_index_0=t,before=a[t],after=b[t],tokens=len(a)))
                diff.append(z)
                paired.append((l,r,z))
                raw=dict(**start,jit_left=l['jit'],jit_right=r['jit'],failed=int(l['failed'])+int(r['failed']),different=z['different'])
                for metric in metrics:
                    if l.get(metric) and r.get(metric):
                        x,y=float(l[metric]),float(r[metric])
                        raw[metric+'_base']=x;raw[metric+'_after']=y
                        raw[metric+'_pct']=100*(y/x-1) if x else None
                per.append(raw)
            data=dict(left=left,right=right,work=k,pairs=len(paired),n=sum(z['n'] for _,_,z in paired),different=sum(z['different'] for _,_,z in paired),errors=sum(z['errors'] for _,_,z in paired),jit_pairs=sum(bool(int(l['jit'])+int(r['jit'])) for l,r,_ in paired))
            for metric in metrics:
                if not all(l.get(metric) and r.get(metric) for l,r,_ in paired):continue
                xs,ys=zip(*[(float(l[metric]),float(r[metric])) for l,r,_ in paired])
                x,y=st.median(xs),st.median(ys)
                pcts=[100*(b/a-1) for a,b in zip(xs,ys) if a]
                data[metric+'_base']=x;data[metric+'_after']=y
                data[metric+'_pct']=100*(y/x-1) if x else None
                detailed.append(dict(**{key:data[key] for key in list(data)[:8]},metric=metric,before=x,after=y,delta=y-x,pct=data[metric+'_pct'],pair_min=min(pcts,default=None),pair_max=max(pcts,default=None),left_min=min(xs),left_max=max(xs),right_min=min(ys),right_max=max(ys)))
            agg.append(data)
    for (job,k,s),row in sorted(rows.items()):
        if s!='formal-1':continue
        trials=[j for j in ids[job] if j.startswith(k+'@formal-')]
        if len(trials)<2:continue
        vals=[ids[job][key]['ids'] for key in sorted(trials)]
        counts=[len(set(tuple(seq) for seq in pack if seq is not None)) for pack in zip(*vals)]
        summ.append(dict(job=job,work=k,reps=len(vals),unique_reqs=len(counts),requests_drifting=sum(n>1 for n in counts),requests_missing=sum(n==0 for n in counts)))
    for file,items in [('sequence-pairs',diff),('first-forks',forks),('medians',agg),('paired',per),('metric-ranges',detailed),('repeat-drift',summ)]:
        save(dest/(file+'.csv'),items)
    return agg
if __name__=='__main__':
    args=sys.argv[1:]
    data=compare(Path(args[0]),[v.split(':') for v in args[2:]],Path(args[1]))
    for z in data:
        print(z['left'],z['right'],z['work'],z['n'],z['different'],z['jit_pairs'],*(round(z.get(m+'_pct') or 0,2) for m in ['output_tps','ttft_p50_ms','tpot_p95_ms','itl_p95_ms']))

