"""Use the frozen qualification client and replay the same windows for each arm."""
import sys
import json
from pathlib import Path

ns={}
for f in ('client-b.py','workloads.py'):
    exec(compile(Path(f).read_bytes(),f,'exec'),ns)
root=Path(sys.argv[1])
def rpc(method,*args):
    return ns['post']('/collective_rpc',json=dict(method=method,args=list(args)))['results']
meta=rpc('qualification_config')
(root/'effective.json').write_text(json.dumps(meta))
budget,arm,round_id=root.name.split('-')
assert len(meta)==2 and all(x['enabled']==arm.startswith('C') and x['tp']==2 and (budget!='fixed' or x['blocks']==3072) for x in meta)
cases=[('fixed',1),('mixed',8),('azure',32),('azure',64),('dynamic',64),('dynamic',128)]
def window(case,c,rep):
    if case=='azure':return ns['public_trace'](c,rep)[0]
    if case=='fixed':return ns['burst']('fixed'+str(rep),[ns['prompt'](i,128) for i in range(c)],[32]*c)
    return ns['scenario'](c,rep)
for rep in (-1,int(round_id)):
    for case,c in cases:
        with (root/'windows.jsonl').open('a') as f:
            print(json.dumps(dict(rep=rep,case=case,c=c,requests=window(case,c,rep))),file=f)
rpc('audit','route')
try:window('dynamic',16,0)
finally:rpc('audit','off')

# Separate diagnostic after all timed and route windows; next service starts fresh.
if root.name == 'fixed-C1-0':
    rpc('controller_widths',True)
    try:
        for m in (129,256,512):
            ns['complete']('width-diagnostic',0,ns['prompt'](0,m),1)
    finally:
        (root/'controller-widths.json').write_text(json.dumps(rpc('controller_widths',False)))
