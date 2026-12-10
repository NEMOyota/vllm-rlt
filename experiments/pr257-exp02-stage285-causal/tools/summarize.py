import argparse,csv,hashlib,itertools,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np,torch

torch.set_num_threads(1)
root=Path(sys.argv[1]);out=root/'analysis';states=json.loads((out/'prestate_manifest.json').read_text())
def save(p,v):(out/p).write_text(json.dumps(v,indent=2)+'\n')
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def sha(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def compare(x,y):
 a=x.contiguous();b=y.contiguous();assert a.dtype==b.dtype and a.shape==b.shape
 bad=(a.view(torch.uint8).reshape(a.numel(),a.element_size())!=b.view(torch.uint8).reshape(b.numel(),b.element_size())).any(1)
 u=a.flatten().double();v=b.flatten().double();d=(u-v).abs();nx=u.norm();ny=v.norm()
 return dict(dtype=str(a.dtype),shape=list(a.shape),equal=not bool(bad.any()),nelements=a.numel(),neq=int(bad.sum()),fraction=float(bad.double().mean()),max_abs=float(d.max()),mean_abs=float(d.mean()),rel_l2=float(d.norm()/nx) if nx else None,cos=float((u@v)/(nx*ny)) if nx*ny else None,nan_B=int(u.isnan().sum()),nan_C=int(v.isnan().sum()),inf_B=int(u.isinf().sum()),inf_C=int(v.isinf().sum()),first_index=[int(i) for i in np.unravel_index(int(bad.nonzero()[0]),a.shape)] if bad.any() else None)
accepted={}; excluded={}; holders=defaultdict(list); entries=[]; rawindex=[]; output_hashes={}; isolation={}; obs=defaultdict(lambda:defaultdict(dict))
for n,v in states.items():
 d=Path(v['0']['raw']);argv=json.loads((d.parent/'argv.json').read_text());probe='TRACE_LAYER=1' in argv
 shape=v['0']['target'];rows=shape[1];role='R3' if v['0']['required'] else ('R2' if shape[2]==8 else 'R1')
 good=({5:'R1',8:'R2'}.get(len(rows))==role or (role=='R3' and len(rows)==5 and shape[2]==8))
 delay='DELAY_CONTROLS=1' in argv
 expected=[(str(i),64) for i in range(5)]
 good=good and all([(r[0],r[1]) for r in rv['target'][1][:5]]==expected and rv['target']==shape for rv in v.values()) and len(v)==4
 if delay:good=good and role=='R2' and sorted(r[0] for r in rows[5:])==['5','6','7']
 if not good or any(s.get('prestate_mismatches_vs_first', ['missing']) or s['fallback'] for s in v.values()):excluded[n]='geometry/prestate/replay gate';continue
 accepted[n]=dict(arm=role,probe=probe,path=str(d),control_positions=[x[1] for x in rows[5:]],imported=[json.loads(f.read_text()) for f in sorted(d.glob('import-*.json'))]);holders[role,probe].append(n)
 isolation[n]=[json.loads(f.read_text()) for f in sorted(d.glob('isolation-*.json'))]
 output_hashes[n]={}
 for rank in range(4):
    p=d/f'post-{rank}.pt';f=load(p);post={k:t[:5] for k,t in f['post'].items()}; output_hashes[n][rank]={k:sha(t) for k,t in post.items()}
    fields={f'persist.{k}':t for k,t in post.items()};fields.update({k:t[:5] for k,t in f['taps'].items()})
    obs[n][rank]=fields
    rawindex.extend(dict(attempt=n,role=role,rank=rank,name=k,dtype=str(t.dtype),shape=list(t.shape),source=str(p),logical_rows=[r[0] for r in json.loads((d/f'timeline-{rank}.json').read_text())['timeline'][-1][1][:5]],position=64) for k,t in fields.items())
for probe in (False,True):
 for l,r in itertools.combinations(('R1','R2','R3'),2):
    if not holders[l,probe] or not holders[r,probe]:continue
    ln,rn=holders[l,probe][0],holders[r,probe][0]
    for rank in range(4):
     left,right=obs[ln][rank],obs[rn][rank]
     for k in sorted(left.keys()&right.keys()):
      for j in range(5):entries.append(dict(pair=l+'-'+r,probe=probe,left=ln,right=rn,rank=rank,logical_row='qualC8s'+str(j),pos=64,op=k,**compare(left[k][j],right[k][j])))
repeat={}
for role in ('R1','R2','R3'):
 runs=holders[role,False]; taps=holders[role,True]; ref=runs[0] if runs else None
 repeat[role]=dict(unprobed=runs,probed=taps,post_equal_to_first={n:output_hashes[n]==output_hashes[ref] for n in runs+taps} if ref else {})
save('repeatability_report.json',repeat);save('tensor-index.json',rawindex);save('isolation-detail.json',isolation);save('qualified-attempts.json',dict(accepted=accepted,excluded=excluded))
if entries:
 with (out/'pairwise.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
diff={}
for row in entries:
 if not row['equal']:
    key=f"{row['pair']}-{row['probe']}"
    o=diff.setdefault(key,{}).setdefault(row['op'],dict(rows=0,rank_set=[],max_abs=0,unequal_elements=0))
    o['rows']+=1;o['rank_set']=sorted(set(o['rank_set'])|{row['rank']});o['max_abs']=max(o['max_abs'],row['max_abs']);o['unequal_elements']+=row['neq']
save('differences.json',diff);print(repeat,flush=True)
