import sys,os,time,json,requests,threading
from pathlib import Path
import concurrent.futures as cf
arm=sys.argv[1];root=Path(arm)
exec(Path('legacy-client.py').read_text().split('def write(')[0])
lens=[32,128,256,511,512,1023,1025,4096];outs=[8,32,24,16,48,32,64,128]
def rpc(mode):
    x=requests.post(url+'/collective_rpc',json=dict(method='focus',args=[mode],timeout=150),timeout=170);x.raise_for_status()
def run(name,i,trace=False):
    idx=list(range(8));ls=lens.copy();osz=outs.copy()
    if name=='solo':idx=[7]
    if name=='short7':idx=idx[:7]
    if name=='equalshort':ls=[128]*8;osz=[128]*8
    if name=='equallong':ls=[4096]*8;osz=[128]*8
    if name=='oneplus7':ls=[128]*7+[4096];osz=[32]*7+[128]
    if name=='equalout':osz=[44]*8
    if name=='equalprompt':ls=[948]*8
    if name=='drain':ls=lens;osz=[1]*7+[128]
    if name=='decodeonly':ls=[32]*8
    if name=='replacement':idx*=2
    ins=[prompt(j,ls[j]) for j in idx];o=[osz[j] for j in idx]
    label=('mixtrace' if trace else 'mixrun')+name+str(i)
    if name=='solo':label+='solo'
    if name in ('stagger','replacement'):
        with cf.ThreadPoolExecutor(8) as ex:
            jobs=[]
            for j,(ids,n) in enumerate(zip(ins,o)):
                jobs.append(ex.submit(req,label,j,ids,n,True))
                if name=='stagger':time.sleep(.10)
            rows=[j.result() for j in jobs]
    else: rows=burst(label,ins,o)
    return dict(case=name,i=i,idx=idx,requests=rows)
heavy=arm in ('p4graph','n4graph') or arm.endswith('1graph')
names=['mixed','solo','short7','equalshort','equallong','oneplus7','equalout','equalprompt','drain','decodeonly','stagger','replacement'] if heavy else ['mixed','solo','drain','equalshort']
with (root/'waves.jsonl').open('a',buffering=1) as f:
    for name in names:
        for i in (-1,0,1,2):
            print(json.dumps(run(name,i)),file=f)
        print('measured',name,flush=True)
    for name in ['mixed','equalshort']:
        rpc('on-'+name)
        try: row=run(name,9,True)
        finally:rpc('off')
        (root/(name+'-trace-client.json')).write_text(json.dumps(row))
if arm.startswith('p') and 'graph' in arm:
    with (root/'paired.jsonl').open('w',buffering=1) as f:
        for i,align in enumerate((False,True,True,False,False,True,True,False)):
            ins=[prompt(j,n) for j,n in enumerate(lens)]
            rs=burst(('syncwave' if align else 'mixrun')+'ab'+str(i),ins,outs)
            print(json.dumps(dict(i=i,align=align,requests=rs)),file=f)

if arm=='p4graph':
    with (root/'priority.jsonl').open('w',buffering=1) as f:
        for i,policy in enumerate(('mixrun','preferprefill','preferdecode','preferdecode','mixrun','preferprefill','preferprefill','preferdecode','mixrun')):
            rs=burst(policy+'q'+str(i),[prompt(j,n) for j,n in enumerate(lens)],outs)
            print(json.dumps(dict(i=i,policy=policy,requests=rs)),file=f)
