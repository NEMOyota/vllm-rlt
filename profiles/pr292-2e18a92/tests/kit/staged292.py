"""Controlled C8 scheduling diagnostic. Time is measured from resume, outside formal runs."""
import statistics as st,concurrent.futures as cf,time,json,hashlib
from measure292 import requests,one,clock,put,quant
def run(d,url,work,rpc,drain,note):
    base=d/'queued';base.mkdir()
    jobs=work['Mixed-C8']['jobs']
    assert len(jobs)==8 and [len(j['prompt']) for j in jobs]==sorted(len(j['prompt']) for j in jobs)
    runs=[]
    for index,label in enumerate(('short','long','long','short','short','long','long','short')):
        order=list(range(8))
        if label=='long':order.reverse()
        tag='queued%02d'%index
        requests.post(url+'/pause?mode=keep&clear_cache=false',timeout=30).raise_for_status()
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            fs=[]
            try:
                for i in order:
                    fs.append(ex.submit(one,url,jobs[i],i,tag));time.sleep(.04)
                time.sleep(.1)
                if any(x.done() for x in fs):raise RuntimeError('stage failed')
            finally:
                release=clock()
                requests.post(url+'/resume',timeout=30).raise_for_status()
            rows=[f.result() for f in fs]
        put(base/(tag+'.json'),dict(order=order,release=release,raw=rows))
        assert all(not r.get('error') and r['start']<release<r['events'][0][0] for r in rows)
        drain(d,None)
        info=sorted(rpc('flush_queued292',tag),key=lambda r:r['rank'])
        assert len(info)==2 and info[0]['shape']==info[1]['shape']
        x=info[0]
        first=[(r['events'][0][0]-release)/1e6 for r in rows]
        dur=(max(r['end'] for r in rows)-release)/1e9
        rec=dict(tag=tag,label=label,warm=index<2,first_seen=x['first_seen'],matches_order=x['first_seen']==order,steps=x['steps'],
                 geometry=x['shape'],mixed=x['mixed'],reuse=x['reuse'],calls=x['calls'],
                 seconds=dur,tps=sum(len(v['ids']) for v in rows)/dur,median_ms=st.median(first),p95_ms=quant(first,.95),
                 shorts_ms=st.median([(r['events'][0][0]-release)/1e6 for r in rows if r['index']<4]),per_req_ms=first)
        note(tag,label,x['first_seen'],rec['steps'],'steps',x['reuse'],'reuse',round(rec['median_ms'],2),'ms',rec['geometry'][:8])
        runs.append(rec)
    put(base/'results.json',runs)


def mixed(url,w,tag):
    """Queue all leaders before release to control row order. Diagnostics only."""
    import threading
    jobs=w['jobs']
    ready=[threading.Event() for j in jobs[:-1]]
    requests.post(url+'/pause?mode=keep&clear_cache=false',timeout=30).raise_for_status()
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        fs=[]
        try:
            for i,event in enumerate(ready):
                fs.append(ex.submit(one,url,jobs[i],i,tag,None,event));time.sleep(.023)
            time.sleep(.1)
        finally:requests.post(url+'/resume',timeout=30).raise_for_status()
        for ev in ready:
            if not ev.wait(30):raise RuntimeError('No leader response')
        fs.append(ex.submit(one,url,jobs[-1],len(ready),tag))
        return [f.result() for f in fs]
