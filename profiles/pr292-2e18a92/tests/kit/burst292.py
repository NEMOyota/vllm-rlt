"""Distinguish split first dispatch from a steady decode slowdown. Untimed diagnostic."""
import concurrent.futures as cf,statistics as st,time,json,sys
from pathlib import Path
from measure292 import requests,one,wave,clock,put,quant,read
def run(d,url,work,rpc,drain,note):
    path=d/'burst';path.mkdir()
    (d/'queued').mkdir(exist_ok=True)
    base=work['d8'];jobs=base['jobs']
    assert len(jobs)==8 and all(len(j['prompt'])==32 and j['max_tokens']==48 for j in jobs)
    rows=[]
    modes=['full','split','free']+['free','full','split','free','split','full']*3
    for i,mode in enumerate(modes,30):
        tag='queued%02d'%i
        if mode=='free':
            items=wave(url,base,tag)
            t=min(x['start'] for x in items)
        else:
            # Only the first dispatch is gated. Same HTTP path, no change in the engine.
            requests.post(url+'/pause?mode=keep&clear_cache=false',timeout=30).raise_for_status()
            n=8 if mode=='full' else 4
            with cf.ThreadPoolExecutor(max_workers=8) as ex:
                fs=[]
                try:
                    for k in range(n):
                        fs.append(ex.submit(one,url,jobs[k],k,tag));time.sleep(.02)
                    time.sleep(.06)
                    if any(f.done() for f in fs):raise RuntimeError('queue not held')
                finally:
                    t=clock()
                    requests.post(url+'/resume',timeout=30).raise_for_status()
                if n<8:
                    time.sleep(.005)
                    for k in range(n,8):
                        fs.append(ex.submit(one,url,jobs[k],k,tag))
                items=[f.result() for f in fs]
        put(path/(tag+'.json'),dict(mode=mode,origin=t,raw=items))
        assert all(not r.get('error') and t<r['events'][0][0] for r in items)
        drain(d,None)
        a,b=sorted(rpc('flush_queued292',tag),key=lambda x:x['rank'])
        assert a['shape']==b['shape'] and a['steps']==b['steps']
        ss=read(d/'queued'/(tag+'-0.json'))
        first=[(r['events'][0][0]-t)/1e6 for r in items]
        seconds=(max(x['end'] for x in items)-t)/1e9
        interior=[(x['events'][j][0]-x['events'][j-1][0])/1e6 for x in items for j in range(5,len(x['events'])-3)]
        rec=dict(tag=tag,mode=mode,warm=i<33,cols=len(ss[0]['rows']),width=ss[0]['width'],first_order=a['first_seen'],geometry=a['shape'],
           physical=[(r['op'],len(r['rows']),r['width'],sum(z[3] for z in r['rows'])) for r in ss],steps=a['steps'],reuse=a['reuse'],mixed=a['mixed'],
           calls=a['calls'],ttft=st.median(first),ttft95=quant(first,.95),interior=st.median(interior),seconds=seconds,tps=384/seconds)
        rows.append(rec)
        note('burst',mode,rec['cols'],a['steps'],a['mixed'],round(rec['tps'],2))
    put(path/'results.json',rows)

