from pathlib import Path
import json,csv,sys
import numpy as np
from collections import Counter
root=Path(sys.argv[1]); table=[]
for session in ['A1','B1','B2','A2']:
    p=root/session/'formal'/'Variable-C8.json'
    if not p.exists():continue
    data=json.load(p.open())['raw']
    gaps=[]
    for x in data:
        if x.get('error') or any(n!=1 for _,n in x['events']):continue
        for k,((l,_),(r,_)) in enumerate(zip(x['events'],x['events'][1:])):
            overlap=[z['index'] for z in data if z['index']!=x['index'] and z['start']<r and z['events'][0][0]>l]
            next_start=[z['index'] for z in data if z['index']!=x['index'] and l<=z['start']<r]
            gaps.append(dict(session=session,i=x['index'],after_token=k+1,ms=(r-l)/1e6,begin=l,end=r,concurrent_ttft=len(overlap),other_arrivals=len(next_start)))
    table+=gaps
    print(session,'gaps/over20/over25/over30/coincident new starts/coincident TTFT/complete TTFT overlaps')
    print(len(gaps),*[sum(g['ms']>t for g in gaps) for t in (20,25,30)],
       sum(x['other_arrivals']>0 and x['ms']>20 for x in gaps),
       sum(x['concurrent_ttft']>0 and x['ms']>20 for x in gaps),sum(x['concurrent_ttft']>0 for x in gaps))
    for mask in [True,False]:
        values=[g['ms'] for g in gaps if bool(g['concurrent_ttft'])==mask]
        print('during_other_TTFT',mask,len(values),list(map(float,np.percentile(values,[50,95,99]).round(2))) if values else None)
    print('largest ten',[(g['i'],g['after_token'],round(g['ms'],2)) for g in sorted(gaps,key=lambda z:-z['ms'])[:10]])
with open(root/'variable-itl.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]))
    w.writeheader();w.writerows(table)
