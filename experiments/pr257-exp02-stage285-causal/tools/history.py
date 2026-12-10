import csv,json,sys,zipfile,io
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]); idx=json.loads((root/'tensor-index.json').read_text())['records']
target=[r for r in idx if r[0]=='tp4-sync-168' and r[3]<=285]
byarm={a:{(r[2],r[3],r[7]):r for r in target if r[1]==a} for a in 'BC'}
handles={p:zipfile.ZipFile(root/p) for p in {r[-1] for r in target}}
seen={}
with open('historical-stage285.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['rank','stage','key','B_id','C_id','position','nelements','dtype','shape','bit_diff','max_abs','mean_abs','rel_l2','cosine','nan_B','nan_C','inf_B','inf_C','first_flat'])
 for k in sorted(byarm['B'].keys()&byarm['C'].keys()):
    l,r=[byarm[a][k] for a in 'BC']
    x,y=[np.load(io.BytesIO(handles[t[-1]].read(k[2]+'.npy')),allow_pickle=False) for t in (l,r)]
    diff=np.flatnonzero(np.any(x.view(np.uint8).reshape(x.size,x.itemsize)!=y.view(np.uint8).reshape(y.size,y.itemsize),axis=1));a,b=x.ravel().astype('d'),y.ravel().astype('d');d=np.abs(a-b)
    nx,ny=np.linalg.norm(a),np.linalg.norm(b)
    w.writerow([*k,l[5],r[5],l[6],x.size,x.dtype,x.shape,len(diff),d.max(initial=0),d.mean() if d.size else None,np.linalg.norm(d)/nx if nx else None,np.dot(a,b)/(nx*ny) if nx*ny else None,np.isnan(a).sum(),np.isnan(b).sum(),np.isinf(a).sum(),np.isinf(b).sum(),diff[0] if len(diff) else None])
    g=seen.setdefault((k[0],k[1]<285),[0,0]);g[bool(len(diff))]+=1
print(seen)
