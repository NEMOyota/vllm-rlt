from pathlib import Path
from collections import Counter
import numpy as np,json
def load(p):return json.loads(p.read_text())
def arrays(a,b):
    if not a.exists() or not b.exists():return {}
    with np.load(a) as x,np.load(b) as y:
        keys=sorted(set(x.files)&set(y.files));bad=[];mx=0
        for k in keys:
            l,r=x[k],y[k]
            if not np.array_equal(l,r):
                finite=np.isfinite(l)&np.isfinite(r)
                bad.append(k);mx=max(mx,float(np.max(np.abs(l[finite]-r[finite]),initial=0)))
        return dict(count=len(keys),equal=len(keys)-len(bad),different=bad,max_abs=mx,missing=sorted(set(x.files)^set(y.files)))
out=[]
for tp,arm in ((2,'t2forced'),(4,'t4force-detail')):
    d=Path(arm)
    if not d.exists():continue
    pick=lambda z:load(d/('history-'+z+'-r0.json'))
    for temp in (0,85):
        variants=[]
        for shape in ('early','matched','physical','plain'):
            variants.append((shape+'-uninterrupted',shape+'-resume'))
        for ending in ('resume','uninterrupted'):
            for shape in ('early','matched','plain'):
                variants.append((shape+'-'+ending,'physical-'+ending))
        for l,r in variants:
            l=f'{temp}-{l}';r=f'{temp}-{r}'
            if not (d/('history-'+l+'-r0.json')).exists() or not (d/('history-'+r+'-r0.json')).exists():continue
            a={(j,k):row for row in pick(l) for j,k in [row[:2]] if j<3};b={(j,k):row for row in pick(r) for j,k in [row[:2]] if j<3}
            keys=sorted(set(a)&set(b));diff=[]
            for key in keys:
                u,v=a[key],b[key]
                if u[5]!=v[5] or u[3][0]!=v[3][0]:
                    diff.append(dict(row=key[0],output_index=key[1],seed_a=u[2],seed_b=v[2],chosen_a=u[5],chosen_b=v[5],top_a=u[3][:2],top_b=v[3][:2],margin_a=u[4][0]-u[4][1],margin_b=v[4][0]-v[4][1]))
            scores=arrays(d/f'history-{l}-r0.npz',d/f'history-{r}-r0.npz')
            states=arrays(d/f'recompute-states-{l}-r0.npz',d/f'recompute-states-{r}-r0.npz')
            geom=lambda tag:load(d/f'recompute-geometry-{tag}.json')
            out.append(dict(tp=tp,left=l,right=r,total=len(keys),missing=sorted(set(a)^set(b)),seed_matches=sum(a[k][2]==b[k][2] for k in keys),chosen_matches=sum(a[k][5]==b[k][5] for k in keys),top1_matches=sum(a[k][3][0]==b[k][3][0] for k in keys),logits=scores,states=states,divergences=diff,prefill_geometry_same=geom(l)==geom(r)))
Path('matched-history-index.json').write_text(json.dumps(out,indent=1,allow_nan=False))
