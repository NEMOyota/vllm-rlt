"""Read the first Coda following the tested Prelude, with its original row mapping."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
out={}
for r in json.loads((root/'tensor-index.json').read_text())['records']:
    case,arm,rank,step,row,req,pos,key,dtype,shape,path=r
    if case!='tp4-sync-168' or step!=289 or not key.endswith(':logits'):continue
    with np.load(root/path) as z:
        x=z[key].ravel();order=np.argsort(-x,kind='stable')[:5]
        out.setdefault((rank,row),{})[arm]=(x,req,order)
result=[]
for (rank,row),arms in sorted(out.items()):
    a,req,ids=arms['B'];b,req2,ids2=arms['C']
    result.append(dict(stage=289,position=64,rank=rank,row=row,requests=[req,req2],neq=int(np.sum(a.view('u4')!=b.view('u4'))),max_abs=float(np.abs(a-b).max()),top5_B=ids.tolist(),top5_C=ids2.tolist(),scores_B=a[ids].tolist(),scores_C=b[ids2].tolist(),margin_B=float(a[ids[0]]-a[ids[1]]),margin_C=float(b[ids2[0]]-b[ids2[1]]),argmax_equal=int(ids[0])==int(ids2[0])))
Path('historical-logits.json').write_text(json.dumps(result,indent=2)+'\n')
