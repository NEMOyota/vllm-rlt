"""Compare the same real row on rank-local tensors, with forced identical histories."""
from pathlib import Path
import json,collections,numpy as np
out={}
for arm in ('t2dense','t4dense'):
 d=Path(arm)
 for c in sorted(d.glob('padPadded-states-r*.npz')):
    r=c.stem.rsplit('r',1)[1]; key=f'{arm}/r{r}';rows=out[key]={}
    for label in ('Exact','Physical'):
        other=d/f'pad{label}-states-r{r}.npz'
        if not other.exists():continue
        grouped=collections.defaultdict(list);mismatch=[];empty=[]
        with np.load(c) as l,np.load(other) as h:
            for name in l.files:
                if name not in h:continue
                x,y=l[name],h[name]
                if x.shape!=y.shape:mismatch.append(name);continue
                if not x.size:empty.append(name);continue
                delta=np.abs(x-y)
                v=float(np.max(delta,initial=0));rel=float(np.linalg.norm(delta.astype(np.float64))/(1e-12+np.linalg.norm(y.astype(np.float64))))
                grouped[name.split(':')[1]].append([name,v,rel,bool(np.array_equal(x,y))])
            missing=sorted(set(l.files)^set(h.files))
        rows[label]=dict(categories={k:dict(n=len(vs),same=sum(z[3] for z in vs),max_abs=max(z[1] for z in vs),max_rel_l2=max(z[2] for z in vs),worst=max(vs,key=lambda z:z[1])[0]) for k,vs in grouped.items()},missing=missing,empty=empty,shape_mismatch=mismatch,all_results=grouped)
    p=d/f'padPadded-slots-r{r}.json'
    data=json.loads(p.read_text())
    geometry=[v for v in data if len(v)==7];guards=[w for v in data if v[0]=='canaries' for w in v[1]]
    rows['isolation']=dict(stages=len(geometry),bad=[v for v in geometry if v[1]!=v[3] or v[1]!=v[4] or set(v[5])!={0} or set(v[6])!={-1}],canaries=len(guards),changed=[w for w in guards if not w[-1]],errors=[v for v in data if isinstance(v[0],str) and v[0].endswith('failed')])
Path('states.json').write_text(json.dumps(out,indent=1))

logits={}
for tp in (2,4):
    d=Path(f't{tp}dense'); w=logits[str(tp)]={}
    w['logits']={}
    def read_np(pt):
        result={}
        for f in sorted(pt):
            with np.load(f) as z:
                for k in z.files:
                    if k.endswith(':logits'):result.setdefault(k,z[k])
        return result
    nat=Path(f't{tp}native')
    arrays={k:read_np(d.glob('pad'+k+'-states-r*.npz')) for k in ['Exact','Padded','Physical']}
    arrays.update({'D'+k:read_np(nat.glob('native-'+k+'-r*.npz')) for k in ('Physical','Padded')})
    for a,b in [('Exact','Padded'),('Padded','Physical'),('DPadded','DPhysical'),('Padded','DPadded'),('Physical','DPhysical')]:
        rows=[]
        for k in sorted(arrays[a].keys() & arrays[b].keys()):
            x,y=arrays[a][k],arrays[b][k]
            order_x=np.argsort(x)[-2:];order_y=np.argsort(y)[-2:]
            finite=np.isfinite(x)&np.isfinite(y)
            rows.append(dict(key=k,exact=bool(np.array_equal(x,y)),max_abs=float(np.max(np.abs(x[finite]-y[finite]),initial=0)),finite_mask_equal=bool(np.array_equal(np.isfinite(x),np.isfinite(y))),top1_equal=bool(order_x[-1]==order_y[-1]),margin_a=float(x[order_x[-1]]-x[order_x[-2]]),margin_b=float(y[order_y[-1]]-y[order_y[-2]])))
        w['logits'][a+' vs '+b]=rows

Path('native-logits.json').write_text(json.dumps(logits,indent=1,allow_nan=False))
