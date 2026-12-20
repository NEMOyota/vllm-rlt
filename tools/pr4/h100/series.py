"""One-node TP2 trials. All model code comes from the pinned trees."""
import sys,json,time,csv,hashlib,re,threading,subprocess,traceback,shutil
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import requests
import runner as rt
import measure as m
import startup

HERE=Path(__file__).resolve().parent
PINS=rt.PINS
WAVES=json.loads((HERE/'waves.json').read_text())
FULL=[[64,1],[128,2],[192,2],[256,2],[512,4]]
PIECE=[16,32,64,72,128,136,192,256,264,320,384,392,448,512]
DEC=[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128]

import community
from client import rpc,wait_drain
ARMS=['F','G1','G2','G3']
SCHEDULE={'G1':'lookahead','G3':'shared_prefill'}
CODES={'A':'vllm','F':'combo','G1':'stack','G2':'stack','G3':'stack'}
C8=['CB8','V8','Mixed-C8']
FAIR=['one-long','arrivals','pressure','refill-long','refill-short','active']
REVERSE=['pressure','active']
INPUTS=json.loads((rt.ROOT/'plans/community-inputs.json').read_text())
MODEL='/opt/rlt-runtime/models/inkling-mini-varloop'
STRIPED='vllm_rlt.worker.multiproc_executor.StripedLoopMultiprocExecutor'

def sha(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,obj):
    with p.open('x') as f:json.dump(obj,f,separators=(',',':'))
def table(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def jobs():
    for phase,arms in [('main',['A',*ARMS]),('tight',ARMS),('reverse',ARMS[::-1]),
                       ('audit',ARMS),('audit-tight',ARMS[::-1])]:
        for arm in arms:
            kind=CODES[arm]
            audit=phase.startswith('audit')
            tight=phase in ('tight','reverse','audit-tight')
            auto=arm!='A'
            opts={'rlt_prefill_capacities':FULL} if auto else {}
            if arm in SCHEDULE:opts['rlt_inkling_scheduling']=SCHEDULE[arm]
            extra=['--async-scheduling-depth','2','--prefill-schedule-interval','1',
                   '--kernel-config','{"enable_jit_warmup":true}']
            if opts:extra+=['--additional-config',json.dumps(opts)]
            names=[] if arm=='A' else REVERSE if phase=='reverse' else FAIR if tight or audit else C8+FAIR
            wc=phase=='main' and arm in ['A','F','G2']
            yield dict(id='native' if arm=='A' else arm,arm=arm,phase=phase,label=phase+'-'+arm,
                       revision=PINS[kind],devices='0,1',family='var',model=MODEL,
                       profile='audit' if audit else 'performance',capacity=1536 if tight else 3072,
                       nmax=128,chunk=512,maxlen=4608,pieces=PIECE,sizes=DEC,watch_scheduler=audit,
                       executor=STRIPED if auto else 'mp',extra=extra,names=names,auto=auto,
                       community=wc,torch_profile=phase=='audit' and arm=='G2',**{'async':True})
def wave(name,rep):
    opts=WAVES[name]
    w=opts[max(0,rep)%len(opts)]
    if rep<0 and w['kind']=='closed':
        return {**w,'jobs':w['jobs'][:w['concurrency']]}
    return w


def dry():
    services=[]
    counts=dict(community=0,c8=0,normal=0,tight=0,reverse=0)
    for c in jobs():
        if c['arm']!='A': rt.verify_tree(rt.source_kind(c))
        cmd=rt.command(c,0)[1:]
        audit=c['profile']=='audit'
        assert all((x in cmd)==audit for x in ['--worker-extension-cls','--scheduler-cls'])
        assert '--profiler-config' not in cmd
        assert ('--compilation-config' in cmd)==c['auto']
        assert ('--additional-config' in cmd)==c['auto']
        assert cmd.count('--distributed-executor-backend')==1
        assert ('rlt_inkling_scheduling' in str(cmd))==(c['arm'] in SCHEDULE)
        if c['auto']:
            assert json.loads(cmd[cmd.index('--additional-config')+1])['rlt_prefill_capacities']==FULL
        for name in c['names']:
            for r in (-1,0,1,2):
                w=wave(name,r)
                assert 0<w['concurrency']<=c['nmax']
                assert all(0<len(j['prompt'])<=c['maxlen']-j['max_tokens'] and j['max_tokens']>1 and j['ignore_eos'] for j in w['jobs'])
                if w['kind']=='arrival':
                    assert len(w['jobs'])==len(w['offsets_ns'])==w['concurrency']
                    assert w['offsets_ns']==sorted(w['offsets_ns'])
                if r>=0 and not audit:
                    kind='c8' if name in C8 else 'normal' if c['phase']=='main' else c['phase']
                    counts[kind]+=1
        wc=3*len(community.CASES) if c['community'] else 0
        counts['community']+=wc
        services.append(dict(config=c,command=cmd,windows=0 if audit else len(c['names'])*3+wc))
    assert counts==dict(community=126,c8=36,normal=72,tight=72,reverse=24)
    assert len(services)==21 and sum(j['windows'] for j in services)==330
    assert set(INPUTS)==set(community.CASES)
    return dict(services=services,counts=counts,formal=sum(counts.values()),input_sha=sha(WAVES),community=INPUTS)

def runwave(url,w,tag):
    rows=w['jobs']; kind=w['kind']
    gate=threading.Barrier(len(rows)) if kind=='barrier' else None
    with ThreadPoolExecutor(max_workers=w['concurrency']) as pool:
        if kind=='arrival':
            launch=threading.Barrier(len(rows)+1)
            def send(i):
                launch.wait(timeout=20)
                while (dt:=start[0]+w['offsets_ns'][i]-m.CLOCK())>0:time.sleep(dt/1e9)
                return m.one(url,rows[i],i,tag,None)
            start=[0]
            outputs=[pool.submit(send,i) for i in range(len(rows))]
            start[0]=m.CLOCK()+30000000
            launch.wait(timeout=20)
            results=[task.result() for task in outputs]
            for r,t in zip(results,w['offsets_ns']):r['scheduled']=start[0]+t
            return results
        return list(pool.map(lambda i:m.one(url,rows[i],i,tag,gate),range(len(rows))))

def stats(c,name,rep,raw):
    w=wave(name,rep);assert len(raw)==len(w['jobs'])
    for item,j in zip(raw,w['jobs']):
        assert item['budget']==j['max_tokens']
        if 'error' not in item:
            assert sum(n for _,n in item['events'])==len(item['ids'])==item['budget']
            assert item['start']<=item['events'][0][0]<=item['events'][-1][0]<=item['end']
    result=dict(phase=c['phase'],arm=c['arm'],workload=name,rep=rep,revision=c['revision'],input_sha=sha(w),
        **m.metrics(raw))
    result['offset_lag_p95_ms']=m.quant([(r['start']-r['scheduled'])/1e6 for r in raw if 'scheduled' in r],.95)
    for k in ['short','long']:
        sub=[r for r,j in zip(raw,w['jobs']) if (len(j['prompt'])<=256)==(k=='short') and 'error' not in r]
        for key in ['ttft_p50_ms','ttft_p95_ms','tpot_p95_ms','itl_p95_ms','itl_p99_ms','e2e_p50_ms','e2e_p95_ms']:
            result[k+'_'+key]=m.metrics(sub)[key] if sub else None
        seq=[r for r in sub if len(r['ids'])>=8 and all(n==1 for _,n in r['events'])]
        result[k+'_eligible']=len(seq)
        for field,v in [('firstgap',[(r['events'][1][0]-r['events'][0][0])/1e6 for r in seq]),
                        ('t8',[(r['events'][7][0]-r['start'])/1e6 for r in seq]),
                        ('early',[(r['events'][7][0]-r['events'][0][0])/1e6 for r in seq])]:
            for q in (50,95,99):result[k+'_'+field+str(q)]=m.quant(v,q/100)
    return result

def metrics(url,d,name):
    res=requests.get(url+'/metrics',timeout=10);res.raise_for_status()
    lines=[line for line in res.text.splitlines() if re.match('vllm:(num_preemptions_total|num_requests_running|num_requests_waiting|kv_cache_usage_perc|request_queue_time_seconds_sum|request_queue_time_seconds_count|request_queue_time_seconds_bucket)[{ ]',line)]
    (d/(name+'.metrics')).write_text('\n'.join(lines)+'\n')

def resources(c,d):
    info=read(d/'resources.json')
    text=(d/'engine.log').read_text(errors='replace')
    assert info['reported_blocks']==[c['capacity']] and len(info['reported_kv_tokens'])==1, info
    if c['arm']!='A':
        n=5*(len(DEC)+len(PIECE)+(len(FULL) if c['auto'] else 0))
        assert info['rlt_graphs_per_worker']==[n],info
        if c['arm']!='B':
            startup.check_candidate(c,info)
            assert info['rlt_shared'][0]==dict(full=DEC,piece=PIECE)
        if c['auto']:
            assert 'RLT shared TP uniform-prefill graphs='+str(tuple((m,n//m) for n,m in FULL)) in text
        if c['arm'] in SCHEDULE:
            assert 'rlt_inkling_scheduling' in text and SCHEDULE[c['arm']] in text
    else:assert not info['rlt_shared'] and not info['rlt_graphs_per_worker']
    assert info['reported_kv_tokens'][0]>0
    return info

def diagnostic(c,d,url):
    """Separate observer service. Do not feed any of these timings to the matched windows."""
    from client import make_request,plan
    ranks=rpc(url,'qualify_info')
    write(d/'ranks.json',ranks)
    assert sorted(r['rank'] for r in ranks)==[0,1]
    assert all(r['joined'] and r['async_sched'] and r['npasses']==3 and r['varloop'] and not r['share']
               and r['blocks']==c['capacity'] and r['graph_count']==185 for r in ranks)
    smoke=dict(plan(1,128,8)[0],request_id='smokederive')
    out=make_request(url,d,smoke)
    assert len(out)==8
    wait_drain(url)
    for i,name in enumerate(c['names']):
        w=wave(name,0)
        tag=f'audit{i}'
        begin=time.monotonic_ns()
        # The native HTTP collective_rpc endpoint stringifies scalar results.
        assert sorted(rpc(url,'count_physical',tag))==['0','1']
        raw=runwave(url,w,tag)
        wait_drain(url)
        physical=rpc(url,'count_physical','OFF')
        end=time.monotonic_ns()
        write(d/(tag+'.json'),dict(name=name,begin=begin,end=end,physical=physical,raw=raw))
        print('OBSERVE',c['label'],name,sum('error' in item for item in raw),physical,flush=True)
    if c.get('torch_profile'):
        model_req=dict(plan(1,128,8)[0],request_id='profiled')
        write(d/'profile-request.json',model_req)
        requests.post(url+'/start_profile',timeout=45).raise_for_status()
        try:
            make_request(url,d,model_req)
            wait_drain(url)
        finally:requests.post(url+'/stop_profile',timeout=150).raise_for_status()
        print('PROFILE',len(list((d/'profile').glob('**/*trace*'))),flush=True)
    flags=[json.loads(l) for l in (d/'scheduler.jsonl').read_text().splitlines() if '"dispatch"' in l]
    assert flags and not any(x['bad_core'] for x in flags)
    assert all(x['d_enabled']==(c['arm']!='F') and x['rf']==(c['arm'] in ('G2','G3')) for x in flags)
    assert all(x['configured']==SCHEDULE.get(c['arm']) for x in flags)

def matched(c,d,url):
    for r in (-1,0,1,2):
        for wi,name in enumerate(c['names']):
            tag=f'p{r+1}w{wi}'
            w=wave(name,r)
            t=time.time_ns()
            raw=runwave(url,w,tag)
            write(d/(tag+'.json'),dict(begin=t,end=time.time_ns(),raw=raw))
            rec=stats(c,name,r,raw)
            with (d/'windows.jsonl').open('a') as f:print(json.dumps(rec),file=f)
            print('WARM' if r<0 else 'WINDOW',c['label'],r,name,round(rec['output_tps'],1),rec['failed'],flush=True)
            if rec['failed']:wait_drain(url)
        metrics(url,d,'rep'+str(r))
    if c['community']:
        env=dict(__import__('os').environ,VLLM_PLUGINS='',HF_HUB_OFFLINE='1')
        with (d/'bench.log').open('xb') as log:
            run=subprocess.run([sys.executable,'-uB',HERE/'community.py',d,url,c['model'],c['arm']],
                            stdout=log,stderr=subprocess.STDOUT,env=env,timeout=5400)
        if run.returncode:
            print((d/'bench.log').read_text()[-1400:],flush=True)
            raise RuntimeError('pinned community client exited early')
        metrics(url,d,'post-W')

def execute(out, select=None):
    out.mkdir(parents=True,exist_ok=False)
    write(out/'plan.json',dry())
    jobs_now=[j for j in jobs() if select is None or j['label'] in select]
    assert jobs_now
    topo=rt.preflight(SimpleNamespace(devices='0,1',tp=2),jobs_now)
    (out/'topology.txt').write_text(topo)
    with (out/'gpu.csv').open('w') as f:
        gpu=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm','--format=csv,noheader,nounits','-l','1'],stdout=f)
        try:
            consecutive=0
            for c in jobs_now:
                label=c['label'];d=out/label;d.mkdir();write(d/'config.json',c)
                status={'start':time.time(),'label':label}
                print('START',label,flush=True)
                try:
                    rt.idle('0,1',55)
                    with rt.server(c,d,d,status) as url:
                        info=resources(c,d)
                        print('READY',label,info['reported_kv_tokens'],info['rlt_graphs_per_worker'],flush=True)
                        if c['profile']=='audit':diagnostic(c,d,url)
                        else:matched(c,d,url)
                    if status['exit']!=0:raise RuntimeError('service returned nonzero')
                    consecutive=0
                except Exception as e:
                    traceback.print_exc()
                    status['error']=repr(e)[:1500]
                    consecutive+=1
                finally:
                    status['end']=time.time();write(d/'status.json',status)
                print('BLOCKED' if status.get('error') else 'END',label,round(status['end']-status['start'],1),flush=True)
                if consecutive>=2:raise RuntimeError('two failed services, inspect evidence before continuing')
        finally:
            gpu.terminate();gpu.wait(timeout=15)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='--dry-run':print(json.dumps(dry(),sort_keys=True))
    elif sys.argv[1]=='--run':execute(Path(sys.argv[2]),sys.argv[3:] or None)
    elif sys.argv[1]=='--verify':
        import audit
        audit.verify(Path(sys.argv[2]))
    else:raise ValueError('operation')
