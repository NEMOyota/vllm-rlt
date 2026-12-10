import sys,json
from pathlib import Path
import torch,numpy as np
root=Path(sys.argv[1]); out=root/'analysis'; hist=Path(sys.argv[2])
cfg=json.loads((out/'qualified-attempts.json').read_text())['accepted']
result={}
for role,old in [('R1','B'),('R3','C')]:
 rec=next(x for x in cfg.values() if x['arm']==role and not x['probe']);p=Path(rec['path'])
 ranges=None
 for t in (root/'runs').glob('*/*/data/entry-0.pt'):
    state=torch.load(t,map_location='cpu',weights_only=False,mmap=True);ranges=state.get('stream_ranges')
    if ranges:break
 if not ranges:continue
 result[role]=[]
 for rank in range(4):
    post=torch.load(p/f'post-{rank}.pt',map_location='cpu',weights_only=False)['post']
    with np.load(hist/old/'data'/f'padRecovery-states-r{rank}.npz') as z:
      for row in range(5):
       prefix='8-64-prelude-0'+(f'-row{row}' if row else '')+':layer0.'
       for i,n in enumerate(['conv0','conv1','conv2','conv3','kv']):
        x=post['model.layers.0.attn' if n=='kv' else 'model.layers.0.conv_state'][row]
        if n!='kv':
            off,width=ranges[i];x=x[:,off:off+width]
        y=z[prefix+n];a=x.float().numpy()
        assert a.shape==y.shape,(a.shape,y.shape)
        result[role].append(dict(rank=rank,row=row,key=prefix+n,equal=np.array_equal(a.view('u4'),y.view('u4')),max_abs=float(np.abs(a-y).max())))
(out/'historical-post-validation.json').write_text(json.dumps(result,indent=2,default=bool))
print({k:(sum(r['equal'] for r in rows),len(rows)) for k,rows in result.items()})
