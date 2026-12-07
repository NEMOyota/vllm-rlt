import sys,os,time,json,requests,threading
from pathlib import Path
import concurrent.futures as cf
arm=sys.argv[1];root=Path(arm)
exec(Path('legacy-client.py').read_text())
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
