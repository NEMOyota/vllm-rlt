"""Compare actual per-step shapes and IDs, not just the concurrency label."""
import sys,re,json
import numpy as np
from pathlib import Path
from collect import read,save
def index(d,rank):
    entries={}
    shape=d/f'geometry-{rank}.jsonl'
    stream=[json.loads(line) for line in shape.open()] if shape.exists() else []
    for x in read(d/'screen.json'):
        prefix=d/'logits'/f"{x['vector']}-{rank}"
        meta=read(prefix.with_suffix('.json'))
        if not meta:continue
        ids=[re.search(r'p292(?:fork|fixed)\d+r\d+',i)[0] for i in meta['batch_ids']]
        sig=[]
        for ev in stream:
            row=next((r for r in ev['order'] if r[0]==x['vector']),None)
            if row is None or row[1]>meta['position']:continue
            sig.append((ev['op'],ev['depth'],ev['width'],ev['mode'],ev['hit'],ev['order']))
        vals=np.load(prefix.with_suffix('.npy'),allow_pickle=False)
        assert len(vals) and vals.ndim==1
        top=np.argsort(-vals)[:2]
        record=dict(tag=x['tag'],work=x['k'],request=x['i'],first_index_0=x['fork'],mode=x['kind'],rank=rank,
            pos=meta['position'],history_matched=x['history_ok'],sample=x['token'],rows=len(ids),live=meta['live'],width=meta['width'],
            row=meta['index'],first=int(top[0]),second=int(top[1]),top1_logit=float(vals[top[0]]),
            top2_logit=float(vals[top[1]]),margin=float(vals[top[0]]-vals[top[1]]),ties=int((vals==vals.max()).sum()),
            finite=meta['finite'],sample_is_top=vals[x['token']]==vals.max(),passes=len(sig),order='/'.join(s[-3:] for s in ids))
        entries[x['vector']]=(record,vals,x['prefix'],sig,ids,meta['positions'])
    return entries
def main(l,r,out):
    out.mkdir(parents=True,exist_ok=True);records=[];pairs=[]
    for rank in (0,1):
        a,b=index(l,rank),index(r,rank)
        for tag,q in [(l.name,a),(r.name,b)]:
            for rec,*_ in q.values():records.append(dict(arm=tag,**rec))
        for key in sorted(set(a)&set(b)):
            x,p,t,s,ids,pos=a[key];y,q,u,v,jds,jos=b[key]
            delta=np.abs(p-q)
            same_geometry=bool(s and s==v and ids==jds and pos==jos and x['width']==y['width'])
            pairs.append(dict(left=l.name,right=r.name,**{k:x[k] for k in ['tag','work','request','first_index_0','mode','rank','pos']},
                history_equal=t==u,expected_history=x['history_matched'] and y['history_matched'],
                aligned=same_geometry,token_equal=x['sample']==y['sample'],equal=bool(np.array_equal(p,q)),
                max_abs=float(delta.max()),mean_abs=float(delta.mean()),a_width=x['width'],b_width=y['width'],
                a_sample=x['sample'],b_sample=y['sample'],a_margin=x['margin'],b_margin=y['margin']))
    save(out/'logit-vectors.csv',records);save(out/'logit-pairs.csv',pairs)
    good=[r for r in pairs if r['aligned'] and r['expected_history']]
    summary=dict(left=l.name,right=r.name,records=len(records),pairs=len(pairs),aligned_and_matching_history=len(good),
                 unequal_logits=sum(not r['equal'] for r in good),unequal_tokens=sum(not r['token_equal'] for r in good),
                 nonfinite=sum(not r['finite'] for r in records),non_top_choices=sum(not r['sample_is_top'] for r in records))
    (out/'logits.json').write_text(json.dumps(summary,indent=2)); print(summary)
    assert records and good
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

