"""Decode the archived tensor views by logical row, position and native cache policy."""
import csv, hashlib,json,re,sys
from pathlib import Path
import torch,numpy as np
torch.set_num_threads(1)
root=Path(sys.argv[1]); hist=Path(sys.argv[2]); out=root/'analysis';out.mkdir(exist_ok=True)
def js(p):return json.loads(p.read_text())
def put(p,v):p.write_text(json.dumps(v,indent=2))
def digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def fields(v,groups):
    result={};aliases=[];own=v['owners'];inputs=v['inputs']
    result['embedding']=inputs[0][0,:5].clone();result['positions']=inputs[3][:5].clone()
    for name,desc in own.items():
        m=v['meta'][name];bt=m.get('block_table',m.get('block_table_tensor'))
        assert bt is not None,(name,list(m))
        raw=v['caches'][desc['storage']]; dtype=getattr(torch,desc['dtype'].split('.')[-1]); cache=raw.view(dtype).as_strided(desc['shape'],desc['stride'],desc['offset'])
        block=cache.shape[2];group=groups[name];assert block==group['block']
        win=re.search(r'sliding_window=(\d+)',group['params'])
        # Include exactly the preceding W-1 tokens for sliding reads, full prefix otherwise.
        all_rows=[]
        for j in range(5):
            pos=v['rows'][j][1]; start=max(0,pos-int(win[1])+1) if win else 0
            idx=torch.arange(start,pos);ids=bt[j,idx//block].long()
            assert not bool((ids<=0).any()),(name,j,start,pos,ids)
            rows=cache[ids,:,idx%block].contiguous()
            all_rows.append(rows)
        result[name]=torch.stack(all_rows)
        slots=m['slot_mapping'].tolist(); aliases.append(dict(owner=name,slots=slots,live_unique=len(set(slots[:5]))==5,tail=slots[5:]))
    return result,aliases
def metrics(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype
    x=x.contiguous();y=y.contiguous()
    neq=(x.view(torch.uint8).reshape(x.numel(),x.element_size())!=y.view(torch.uint8).reshape(y.numel(),y.element_size())).any(-1).view(x.shape)
    a=x.double().flatten();b=y.double().flatten();d=(a-b).abs()
    return dict(dtype=str(x.dtype),shape=list(x.shape),equal=not bool(neq.any()),neq=int(neq.sum()),fraction=float(neq.float().mean()),max_abs=float(d.max()),mean_abs=float(d.mean()),rel_l2=float(d.norm()/a.norm()) if a.norm() else None,cosine=float((a@b)/(a.norm()*b.norm())) if a.norm()*b.norm() else None,nan=[int(t.isnan().sum()) for t in (a,b)],inf=[int(t.isinf().sum()) for t in (a,b)],first=neq.nonzero()[0].tolist() if neq.any() else None)
def sig(r):
    return [r[0],[[re.search(r'qualC8s(\d+)',s[0])[1],*s[1:]] for s in r[1]],r[2]]
def history(rank):
    rows=js(hist/f'padRecovery-rank{rank}.json')['rows']
    return [sig([op,sp,pad or sum(s[2] for s in sp)]) for _,_,kind,data,*_ in rows if kind=='stage' for op,sp,pad,_,_ in [data] if sp][:286]
runs=sorted((root/'runs').glob('*/*/data/end-0'),key=lambda p:p.stat().st_mtime)
runs=[p.parent for p in runs if all((p.parent/f'post-{i}.pt').exists() for i in range(4))]
assert runs
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
records=[]; states={};isol={}; obs={}; pairs=[]
for rank in range(4):
    ref=None;baseline_post=None
    for d in runs:
        n=d.parent.name; v=load(d/f'entry-{rank}.pt');post=load(d/f'post-{rank}.pt')
        timeline=js(d/f'timeline-{rank}.json'); trajectory=[sig(r) for r in timeline['timeline']];h=history(rank)
        same=sum(1 for a,b in zip(trajectory,h) if a==b)
        groups={name:g for g in js(d/'ranks.json')[rank]['groups'] for name in g['names']}
        target=trajectory[-1];mask=[(s[0],s[1]) for s in target[1][:5]]
        states.setdefault(n,{})[rank]=dict(same_historical_stages=same,target=target,required=timeline['required'],fallback=post['fallback'],owners=len(v['owners']),backing_storages=len(v['caches']),raw=str(d),first_trajectory_difference=next((i for i,(a,b) in enumerate(zip(trajectory,h)) if a!=b),None))
        if mask!=[(str(i),64) for i in range(5)] or target[0]!='prelude':continue
        vals,alias=fields(v,groups)
        states[n][rank]['sha256']={k:digest(t) for k,t in vals.items()};isol.setdefault(n,{})[rank]=alias
        if ref is None:ref=vals;baseline_post=post
        bad=[k for k in vals if not torch.equal(vals[k].contiguous().view(torch.uint8),ref[k].contiguous().view(torch.uint8))]
        states[n][rank]['prestate_mismatches_vs_first']=bad
        obs.setdefault(n,{})[rank]={k:digest(t[:5]) for k,t in post['post'].items()}
        for k,t in post['post'].items():
            for row in range(5):
                records.append(dict(attempt=n,reference=runs[0].parent.name,rank=rank,row=row,request=v['rows'][row][0],position=64,tensor=k,**metrics(baseline_post['post'][k][row],t[row])))
        if post.get('taps'):pairs.append((n,rank,target,post['taps']))
        del v,post,vals
for i,(name,rank,target,taps) in enumerate(pairs):
 for other,r,t2,u in pairs[i+1:]:
    if r!=rank:continue
    for k in sorted(taps.keys()&u.keys()):
      for j in range(5):
        records.append(dict(attempt=other,reference=name,rank=rank,row=j,request='qualC8s'+str(j),position=64,tensor=k,**metrics(taps[k][j],u[k][j])))
put(out/'prestate_manifest.json',states);put(out/'padding_isolation_report.json',isol);put(out/'post-hashes.json',obs)
with (out/'operator_comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print([(k,[len(s.get('prestate_mismatches_vs_first',[])) for s in v.values()],v[0]['target']) for k,v in states.items()])
