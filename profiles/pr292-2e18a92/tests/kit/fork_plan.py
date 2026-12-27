"""Select diagnostic targets deterministically from recorded IDs. Never changes measurements."""
import sys,json,re
from pathlib import Path
from collections import OrderedDict
from measure292 import read,put
def main(root,dest,names):
    data={}
    for n in names:
        for f in sorted((root/'out'/n).glob('formal-*/*.json')):
            if f.stem.endswith('-drain'):continue
            v=read(f)
            for i,r in enumerate(v['raw']):
                if 'error' not in r:
                    data.setdefault((v['name'],i),{})[n+'@'+v['stage']]=r['ids']
    goals=[]
    for (k,i),reps in data.items():
        if len(set(tuple(v) for v in reps.values()))<=1:continue
        t=next(j for j,x in enumerate(zip(*reps.values())) if len(set(x))>1)
        vals={name:seq[t] for name,seq in reps.items()}
        a={v for n,v in vals.items() if n.split('@')[0] in names[:2]}
        b={v for n,v in vals.items() if n.split('@')[0] in names[2:4]}
        goals.append(dict(k=k,i=i,t=t,prefix=next(iter(reps.values()))[:t],tokens=vals,stable=bool(len(a)==len(b)==1 and a!=b)))
    goals.sort(key=lambda z:(not z['stable'],z['k']=='Dynamic-C128',z['k'],z['t'],z['i']))
    # At most one ordinary and one stable sample per workload and the first two stable extras.
    seen=set();selected=[]
    for z in goals:
        group=(z['k'],z['stable'])
        if group not in seen and len(selected)<6:seen.add(group);selected.append(z)
    for z in goals:
        if z not in selected and z['stable'] and len(selected)<6:selected.append(z)
    if 'Variable-C8' in {k for k,i in data} and not any(z['k']=='Variable-C8' and z['i']==1 and z['t']==2 for z in selected):
        values=data['Variable-C8',1]
        selected.append(dict(k='Variable-C8',i=1,t=2,prefix=next(iter(values.values()))[:2],tokens={k:v[2] for k,v in values.items()},stable=False,reason="3080 diagnostic, V-01"))
    out=dict(order=names,observed=goals,selected=selected)
    put(dest,out)
    print('Diverging rows',len(goals),'stable',sum(z['stable'] for z in goals),'logit screen',[(x['k'],x['i'],x['t']) for x in selected])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])

