"""Phase B serving and isolation measurements. Run on the loopback HTTP API."""
from pathlib import Path
import concurrent.futures as cf
import json, random, re, sys, threading, time
import requests

exec(Path('wave.py').read_text().split('heavy=')[0])
def write(name,value):
    with (root/(name+'.jsonl')).open('a') as f:print(json.dumps(value),file=f)
def post(path,**kw):
    resp=requests.post(url+path,timeout=kw.pop('timeout',70),**kw)
    resp.raise_for_status()
    return resp.json()
def observe(mode):return post('/collective_rpc',json=dict(method='audit',args=[mode]))
def pause(clear=False):return post('/pause',params=dict(mode='keep',clear_cache=str(clear).lower()))
def resume():return post('/resume')
def group(fn,n):
    pause()
    with cf.ThreadPoolExecutor(n) as pool:
        jobs=[]
        try:
            for i in range(n):
                jobs.append(pool.submit(fn,i))
                time.sleep(.018)
            time.sleep(.25)
        finally:resume()
        return [j.result() for j in jobs]
def metric():
    t=requests.get(url+'/metrics',timeout=5).text
    def val(pattern):return sum(float(m) for m in re.findall(r'^vllm:'+pattern+r'(?:\{[^\n]*\})? ([\d.eE+-]+)',t,re.M))
    return dict(running=val('num_requests_running'),waiting=val('num_requests_waiting'),kv=val('kv_cache_usage_perc'),preempt=val('num_preemptions_total'))
def complete(tag,i,ids,n,seed=0,temp=0,stream=False,notify=None):
    b=dict(model='inkling',prompt=ids,max_tokens=n,temperature=temp,top_k=16 if temp else -1,seed=seed,ignore_eos=True,return_token_ids=True,request_id=tag+'s'+str(i),stream=stream)
    if not stream:
        data=post('/v1/completions',json=b,timeout=160)['choices'][0]['token_ids']
    else:
        data=[]
        with requests.post(url+'/v1/completions',json=b,stream=True,timeout=(5,160)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if line.startswith(b'data: {'):
                    data.extend(json.loads(line[6:])['choices'][0].get('token_ids') or [])
                    if notify is not None and len(data)>=3:notify.set()
    if len(data)!=n:raise ValueError((tag,len(data),n))
    return data
def scenario(case,i):
    if case==8:return run('mixed',i)['requests']
    return burst('bcase'+str(case)+'x'+str(i),[prompt(j,16+8*(j%4)) for j in range(case)],[8+((7*j)%25) for j in range(case)])
def measure():
    for i in (-1,0,1,2):
        for c in ((8,16,32,64) if i%2==0 else (64,32,16,8)):
            v=scenario(c,i)
            write('perf',dict(concurrency=c,i=i,requests=v))
    for c in (16,32,64):
        observe('trace'+str(c))
        try:
            # A single prompt chunk admits all 64 rows. Distinct end times walk the buckets.
            v=group(lambda j:complete('btrace'+str(c),j,prompt(j,7),2+j%17),c)
            write('traced_outputs',[c,v])
        finally:observe('off')
def stochastic():
    for live,physical in [(3,4),(5,8),(7,8)]:
        for seed in (1747,83,9201):
            for rep,decoy in [('shrink',True),('repeat',True),('physical',False)]:
                result=group(lambda j:complete(f'random{live}v{seed}{rep}',j,prompt(j,32),1 if decoy and j>=live else 12,seed+j,.85),physical)
                write('sample',dict(live=live,seed=seed,rep=rep,ids=result))
def preempt(mode):
    for temp in (0,.85):
        def one(tag,events=None):
            return group(lambda j:complete(tag,j,prompt(j,64),96,2411+j,temp,True,events[j] if events else None),3)
        ref=one('preemptref'+mode+str(int(temp*100)))
        ev=[threading.Event() for _ in range(3)]
        with cf.ThreadPoolExecutor(1) as pool:
            job=pool.submit(one,'preempttest'+mode+str(int(temp*100)),ev)
            if not all(e.wait(50) for e in ev):raise RuntimeError('no decoding victim')
            before=metric();status=pause(True)
            try:frozen=metric()
            finally:resume()
            after=job.result()
        write('preempt_test',dict(mode=mode,temp=temp,reference=ref,resumed=after,before=before,frozen=frozen,status=status))
def slots():
    observe('slots')
    try:
        for k in range(5):
            data=group(lambda j:complete('owner'+str(k),j,prompt(j+k,32),6+(j%3),770+j,.75),7)
            write('owners',dict(wave=k,ids=data))
    finally:observe('off')
    def witness(tag):return group(lambda j:complete(tag,j,prompt(j,48),16,43+j,.8),3)
    before=witness('cancelref')
    def cancel(j):
        b=dict(model='inkling',prompt=prompt(j,96),max_tokens=512,ignore_eos=True,stream=True,return_token_ids=True)
        with requests.post(url+'/v1/completions',json=b,stream=True,timeout=90) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if line.startswith(b'data: {') and json.loads(line[6:])['choices'][0].get('token_ids'):return
            raise RuntimeError('empty canceled stream')
    with cf.ThreadPoolExecutor(3) as pool:list(pool.map(cancel,range(3)))
    for _ in range(120):
        drained=metric()
        if drained['running']==drained['waiting']==0:break
        time.sleep(.2)
    after=witness('cancelafter')
    write('cancel',dict(before=before,after=after,drained=drained))
def soak():
    import os
    duration=int(os.environ.get('PRESSURE_SECONDS','600'))
    metrics=requests.get(url+'/metrics',timeout=8).text
    cap=re.search(r'kv_cache_size_tokens="(\d+)"',metrics)
    capacity=int(cap[1]) if cap else 0
    parallel=min(64,max(6,(capacity+419)//420))
    write('pressure_plan',dict(kv_tokens=capacity,clients=parallel,duration_s=duration))
    event=threading.Event()
    def sample():
        while not event.is_set():
            try:write('pressure_metrics',dict(at=time.time(),**metric()))
            except Exception as e:write('pressure_errors',str(e))
            event.wait(1)
    th=threading.Thread(target=sample,daemon=True);th.start()
    t0=time.monotonic();i=0
    import subprocess
    helper=subprocess.Popen([sys.executable,'pressure-extra.py',arm],stdout=(root/'extra-driver.log').open('w'),stderr=subprocess.STDOUT)
    try:
        with cf.ThreadPoolExecutor(parallel) as ex:
            jobs={}
            def submit():
                nonlocal i
                j=i;i+=1
                size=[320,512,720,400,640,896][j%6]
                out=24+j%24
                jobs[ex.submit(complete,'pressure',j,prompt(j,size),out,123+j)]=(j,size,out,time.time())
            for _ in range(parallel):submit()
            while jobs:
                done,_=cf.wait(jobs,timeout=180,return_when=cf.FIRST_COMPLETED)
                if not done:raise RuntimeError('no pressure progress for 180s')
                for f in done:
                    j,size,n,ts=jobs.pop(f);ids=f.result()
                    write('pressure_outputs',dict(j=j,size=size,n=n,t0=ts,t1=time.time(),ids=ids))
                    if time.monotonic()-t0<duration:submit()
    finally:
        helper.wait(timeout=190);event.set();th.join()
    settled=metric()
    for _ in range(35):
        if settled['running']==settled['waiting']==0 and settled['kv']==0:break
        time.sleep(.5);settled=metric()
    write('pressure_end',dict(duration=time.monotonic()-t0,requests=i,metrics=settled))
def checked(name,fn):
    try:fn();print('completed',name,flush=True)
    except Exception as e:
        import traceback
        write('failures',dict(test=name,message=str(e),trace=traceback.format_exc()))
        print('failed',name,type(e).__name__,flush=True)
        if not requests.get(url+'/health',timeout=4).ok:raise
exec(Path('workloads.py').read_text())
try:
    dispatch()
finally:
    if arm=='t4pressure':
        import subprocess
        ident=(root/'id').read_text().strip()
        name=subprocess.check_output(['docker','inspect','-f','{{.Name}}',ident],text=True).strip()
        suffix=Path.cwd().name.split('.')[-1].lower()
        if name!='/phaseb-'+suffix+'-'+arm:raise RuntimeError('unexpected pressure instance')
        subprocess.run(['docker','stop','-t','25',ident],check=True)
        for degree in ('4','2'):
            proc=subprocess.run(['bash','fixed-kv.sh',degree])
            write('continuation',dict(tp=int(degree),exit_code=proc.returncode))
    elif arm=='reference-fixed-tp2' and Path('t4sparse/replacement.jsonl').exists() and not Path('t4cancel-control').exists():
        import os,subprocess
        ident=(root/'id').read_text().strip()
        suffix=Path.cwd().name.split('.')[-1].lower()
        name=subprocess.check_output(['docker','inspect','-f','{{.Name}}',ident],text=True).strip()
        if name!='/phaseb-'+suffix+'-'+arm:raise RuntimeError('unexpected reference instance')
        subprocess.run(['docker','stop','-t','25',ident],check=True)
        for _ in range(360):
            output=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True)
            if not any(k.startswith('phaseb-'+suffix+'-pair01') for k in output.splitlines()):break
            time.sleep(2)
        else:raise RuntimeError('spare pair still occupied')
        subprocess.run(['bash','fixed-kv.sh','4'],env=dict(os.environ,ONLY_CANCEL_VALIDATION='1'),check=True)
    elif arm=='t2pressure' and not Path('t4dense').exists() and 't4pressure' not in __import__('os').environ.get('ARMS','t4pressure'):
        # A TP2-only standalone reproduction has no four-GPU tail to schedule its fixed arms.
        import subprocess
        subprocess.run(['docker','stop','-t','25',(root/'id').read_text().strip()],check=True)
        subprocess.run(['bash','fixed-kv.sh','2'],check=True)
