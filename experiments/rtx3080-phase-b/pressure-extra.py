"""Add real requests gradually when the base KV stress clients leave room."""
from pathlib import Path
import sys,time,json
exec(Path('client-b.py').read_text().split("exec(Path('workloads.py'")[0])
metrics_file=root/'pressure_metrics.jsonl'
for _ in range(45):
    if metrics_file.exists() and metrics_file.stat().st_size:break
    time.sleep(1)
start=json.loads(metrics_file.read_text().splitlines()[0])['at']
duration=json.loads((root/'pressure_plan.jsonl').read_text().splitlines()[0])['duration_s']
limit=start+max(0,duration-50)
target=0;last_change=0;j=0
with cf.ThreadPoolExecutor(30) as pool:
    jobs={}
    while time.time()<limit or jobs:
        now=time.time()
        if now<limit and now-last_change>8:
            m=metric()
            if m['kv']<.93 and m['waiting']<6:target=min(30,target+2)
            elif m['waiting']>8:target=max(0,target-2)
            write('pressure_extra_control',dict(at=now,target=target,**m));last_change=now
        if now<limit:
            while len(jobs)<target:
                j+=1;ts=time.time();size=[768,896,960,864][j%4];n=32+j%16
                job=pool.submit(complete,'pressureextra',j,prompt(j,size),n,1234+j)
                jobs[job]=(j,size,n,ts)
        if not jobs:time.sleep(.5);continue
        done,_=cf.wait(jobs,timeout=1,return_when=cf.FIRST_COMPLETED)
        for f in done:
            j0,size,n,ts=jobs.pop(f)
            try:write('pressure_extra_outputs',dict(j=j0,size=size,n=n,t0=ts,t1=time.time(),ids=f.result()))
            except Exception as e:write('pressure_extra_errors',dict(j=j0,message=str(e)))
