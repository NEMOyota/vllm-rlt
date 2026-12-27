"""External ABBA driver. Runs on restored SSD only. No import of model code here."""
import os,time,sys,json,hashlib,subprocess as sp,signal,shlex,re,shutil,contextlib,traceback,socket
import importlib.metadata as md,importlib.util as iu
from pathlib import Path
from measure292 import put,read,wave,one,stats,sha,compare_tokens,requests,clock
here=Path(__file__).resolve().parent
root=here.parent
out=Path(os.environ['BENCH_OUT'])
name,arm,arch,grid,test,nruns,keys=sys.argv[1:]
diag=test not in ['formal','dry']
fail=test=='fail'
src=Path(os.environ['BENCH_SRC'])
plan=read(here/'settings.json')[arch+'-'+grid]
work=read(here/'work.json')
work.update(read(here/'extras.json'))
arenas=keys.split(',')
nruns=int(nruns)
assert arm.isalpha() and arch in ('nemo','h100') and test in ('formal','dry','route','fail','proof','profile','logits')
assert all(x in work for x in arenas)
assert not (arm in ('E','J') and grid!='miss')
gpus_expected=2
if os.environ.get('CAP640'):
    a=plan['service_args']
    a[a.index('--max-num-batched-tokens')+1]='640'
    a+=['--long-prefill-token-threshold','512']
    i=a.index('--compilation-config')+1; cfg=json.loads(a[i])
    cfg['prefill_cudagraph_capture_token_sizes']+=[520,640]
    a[i]=json.dumps(cfg,separators=(',',':'))
port=18829
url=f'http://127.0.0.1:{port}'
msg="Using LoopMultiprocExecutor for async TP (native output rank)"
issues=[]
def note(*args):print(time.strftime('%F %T',time.gmtime()),*args,flush=True)
def execout(*args):
    return sp.check_output(list(map(str,args)),text=True,timeout=45).strip()
def tryout(*args):
    return sp.run(list(map(str,args)),text=True,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=45).stdout.strip()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gpus():
    return execout('nvidia-smi','--query-gpu=index,name,uuid,pci.bus_id,driver_version,memory.total','--format=csv,noheader')
def processes():return execout('nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader')
def idle(sec):
    end=time.monotonic()+sec
    while True:
        lines=processes()
        if not lines or time.monotonic()>end:return lines
        time.sleep(.8)
def envargs(d,arm,diag,fail,cpus):
    meta=d/'metadata';meta.mkdir()
    paths=[src,here/'snap',meta]
    eps=tuple(md.entry_points(group='vllm.general_plugins',name='rlt'))
    if eps:assert len(eps)==1 and eps[0].value=='vllm_rlt.plugin:register'
    reg=[] if eps else ['rlt = vllm_rlt.plugin:register']
    e=dict(CUDA_VISIBLE_DEVICES='0,1',HF_HUB_OFFLINE='1',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',
           PYTHONDONTWRITEBYTECODE='1',VLLM_LOGGING_CONFIG_PATH=str(here/'log.json'),VLLM_CONFIGURE_LOGGING='1',
           VLLM_SERVER_DEV_MODE='1',VLLM_RAISE_ON_LOGIT_NANS='1',VLLM_LOGGING_LEVEL='INFO',VLLM_PLUGINS='rlt',
           PROMETHEUS_MULTIPROC_DIR=str(d/'prom'),VLLM_NO_USAGE_STATS='1',PYTHONHASHSEED='0')
    (d/'prom').mkdir()
    argv=['taskset','-c',','.join(map(str,cpus['service'])),sys.executable,'-uB',*plan['service_args'],'--port',str(port)]
    if diag:
        paths.append(here/'diag')
        reg.append('ab292 = probe292:register')
        e.update(VLLM_PLUGINS='rlt,ab292',PR292_DIR=str(d),PR292_AUDIT=os.environ.get('AUDIT','0'),PR292_ARM='A' if arm=='A' else 'B',PR292_LOGITS=str(int(test=='logits')),PR292_ROUTE=str(int(test=='route')),PR292_FAIL=str(int(fail)))
        argv[argv.index('snap292.Snapshot')]='diag292.DiagnosticSnapshot'
        if test=='profile':
            (d/'profile').mkdir()
            argv+=['--profiler-config',json.dumps(dict(profiler='torch',torch_profiler_dir=str(d/'profile'),
                torch_profiler_with_stack=False,torch_profiler_use_gzip=True,ignore_frontend=True,
                torch_profiler_record_shapes=False,torch_profiler_with_memory=False,torch_profiler_dump_cuda_time_total=False))]
    if reg:
        dist=meta/'local_ab292-0.dist-info';dist.mkdir()
        (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: local-ab292\nVersion: 0\n')
        (dist/'entry_points.txt').write_text('[vllm.general_plugins]\n'+'\n'.join(reg)+'\n')
    e['PYTHONPATH']=os.pathsep.join(map(str,paths))
    if not diag:
        assert 'PR292_DIR' not in e and '--profiler-config' not in argv and 'ab292' not in e['VLLM_PLUGINS']
    assert '--distributed-executor-backend' not in argv
    put(d/'command.json',dict(argv=argv,env=e,wd=str(d)))
    (d/'serve.sh').write_text('set -eu\ncd '+shlex.quote(str(d))+'\n'+shlex.join(['env',*[k+'='+v for k,v in e.items()],*argv])+'\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('PR292_') and k not in ('PYTHONOPTIMIZE','PYTHONPATH','VLLM_PLUGINS')}
    env.update(e)
    return argv,env
def rpc(method,*args):
    resp=requests.post(url+'/collective_rpc',json=dict(method=method,args=list(args)),timeout=(10,120))
    if not resp.ok:raise RuntimeError(resp.text[:1000])
    return resp.json()['results']
def snap(d,action):
    res=sorted(rpc('out_of_window292',action),key=lambda x:x['rank'])
    put(d/(action+'.json'),res)
    assert [x['rank'] for x in res]==[0,1]
    return res
def drain(d,key):
    t=time.monotonic()
    while True:
        metrics=requests.get(url+'/metrics',timeout=12).text.splitlines()
        values={}
        for line in metrics:
            if line.startswith(('vllm:kv_cache_usage_perc','vllm:num_requests_waiting{','vllm:num_requests_running{','vllm:corrupted_requests_total','vllm:num_preemptions_total')):
                name=line.split('{')[0]
                values[name]=values.get(name,0.)+float(line.split()[-1])
        if all(values.get('vllm:'+name)==0 for name in ['kv_cache_usage_perc','num_requests_waiting','num_requests_running']):break
        if time.monotonic()-t>10:raise RuntimeError(('drain',values))
        time.sleep(.08)
    if key: (d/(key+'.prom')).write_text('\n'.join(metrics)+'\n')
    return values
def validate(d,arm,diag,txt,info):
    assert ((msg in txt)==(arm!='A')),('missing/stray implicit executor marker',arm)
    cfg=json.loads(plan['service_args'][plan['service_args'].index('--compilation-config')+1])
    for x in info:
        assert x['async_sched'] and x['joined'] and x['cache_blocks']==3072
        assert x['layout']=={'passes':3,'variable':True,'shared':False} and x['cuda_arch']==([9,0] if arch=='h100' else [8,6])
        assert x['vllm']==plan['vllm_version'] and x['source'].startswith(str(src)+'/')
        assert x['param_numel']['torch.bfloat16']>0 and len(x['cache'])==96 and all(t['dtype']=='torch.bfloat16' and t['size'] for t in x['cache'])
        assert x['diagnostic_loaded']==diag and x['nan_check']
        assert ('LoopMultiprocExecutor' in x['executor'])==(arm!='A'),x['executor']
        assert x['full']==cfg['decode_cudagraph_capture_request_sizes'] and x['piece']==cfg['prefill_cudagraph_capture_token_sizes']
        assert x['graphs']==5*(len(x['full'])+len(x['piece'])) and all(z[3] for z in x['graph_handles'])
@contextlib.contextmanager
def server(name):
    d=out
    base=Path(plan['service_args'][3])
    pins={k:digest(base/k) for k in plan['model_pins']}
    import platform
    vpath=Path(iu.find_spec('vllm').origin).parent
    facts={k:digest(vpath/k) for k in plan['files']}
    available=sorted(os.sched_getaffinity(0))
    cpus=dict(service=available[:-3],client=available[-3:-1],observer=available[-1])
    env=dict(gpus=gpus(),topo=tryout('nvidia-smi','topo','-m'),cpu=cpus,binding=available,
             python=sys.version,vllm=md.version('vllm'),torch=md.version('torch'),model_pins=pins,files=facts,
             driver=tryout('nvidia-smi'),env={k:v for k,v in os.environ.items() if k.startswith(('VLLM_','NCCL_','OMP_','GLOO_','MKL_','CUDA_VISIBLE_'))})
    put(d/'environment.json',env)
    assert pins==plan['model_pins'] and len(env['gpus'].splitlines())==2
    if facts!=plan['files']:note('vllm file mismatch', [k for k,v in facts.items() if v!=plan['files'][k]])
    assert env['vllm']==plan['vllm_version']
    if arch=='h100':
        assert facts==plan['files']
        assert all('H100' in x for x in env['gpus'].splitlines()) and 'NV' in env['topo']
    assert len(available)>=6
    argv,env=envargs(d,arm,diag,fail,cpus)
    os.sched_setaffinity(0,cpus['client'])
    assert not idle(10),processes()
    note(name,'starting',arm,'diagnostic' if diag else 'no-probe')
    f=(d/'engine.log').open('xb')
    nfile=(d/'gpu.csv').open('xb')
    mon=sp.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm','--format=csv','-lms','1000'],stdout=nfile,stderr=sp.STDOUT)
    start=time.time()
    p=sp.Popen(argv,cwd=d,env=env,start_new_session=True,stdout=f,stderr=sp.STDOUT)
    try:
        while time.time()-start<600:
            if p.poll() is not None:raise RuntimeError(f'{name} exited {p.returncode}')
            try:
                if requests.get(url+'/health',timeout=2).ok:break
            except requests.RequestException:pass
            time.sleep(.5)
        else:raise TimeoutError('readiness')
        ready=time.time()
        info=snap(d,'startup')
        txt=(d/'engine.log').read_text(errors='replace')
        rec=dict(name=name,arm=arm,pid=p.pid,start=start,ready=ready,ready_s=ready-start,
                 actual_kv_tokens=re.findall(r'GPU KV cache size:\s*([0-9,]+) tokens',txt),marker=msg in txt)
        put(d/'service.json',rec)
        note(name,'ready',round(ready-start,2),'s',info[0]['graphs'],'graphs',info[0]['cache_blocks'],'blocks',info[0]['executor'],rec['actual_kv_tokens'])
        validate(d,arm,diag,txt,info)
        yield d,p,cpus
        if not fail:
            requests.get(url+'/health',timeout=8).raise_for_status()
    finally:
        natural=p.poll()
        if natural is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=30)
            except sp.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL); p.wait(timeout=12)
        mon.terminate();mon.wait(timeout=12);f.close();nfile.close()
        left=idle(25)
        put(d/'shutdown.json',dict(at=time.time(),rc=p.returncode,natural_exit=natural,remaining=left,source=arm))
        note(name,'closed',p.returncode,'gpu processes',left or 'none')
        if left:raise RuntimeError('GPU processes remain')
        shutil.rmtree(d/'prom')
def run_wave(d,stage,name,j):
    pd=d/stage;pd.mkdir(exist_ok=True)
    log=d/'engine.log'; start=log.stat().st_size
    w=work[name]
    tag=d.name+stage.replace('-','')+str(j)
    stamp=time.time_ns()
    if w['kind']=='paused_stagger':
        assert test=='route'
        import staged292
        rows=staged292.mixed(url,w,tag)
    else:rows=wave(url,w,tag)
    summ=stats(rows)
    end=time.time_ns()
    file=pd/(name+'.json')
    put(file,dict(name=name,stage=stage,work_sha=sha(w),http=summ,raw=rows,begin_unix_ns=stamp,end_unix_ns=end))
    check=drain(pd,name if stage.startswith('formal') else None)
    with log.open('rb') as f:
        f.seek(start); txt=f.read().decode(errors='replace');stop=f.tell()
    jit=[x[:512] for x in txt.splitlines() if re.search(r'during inference:|autotuning for|capturing CUDA graph|compiling .*graph',x,re.I)]
    put(pd/(name+'-drain.json'),dict(values=check,byte_range=[start,stop],jit=jit))
    if stage.startswith('formal'):
        note(d.name,name,round(summ['output_tps'],2),'tok/s',summ['complete'],'requests',summ['failed'],'failed',len(jit),'jit')
        if jit or summ['failed'] or summ['missing_metrics'] or check.get('vllm:corrupted_requests_total',0):
            issues.append([d.name,name,'review',len(jit),summ['failed'],summ['missing_metrics']])
    elif summ['failed']:raise RuntimeError(('warm failure',name,[r['error'] for r in rows if 'error' in r][:2]))
    if check.get('vllm:corrupted_requests_total',0): raise RuntimeError('nonfinite')
    if summ['failed']:raise RuntimeError(('HTTP failure',summ['failed']))
    return len(jit)
def req(d,tag,job=None):
    job=job or work[arenas[0] if test in ('proof','profile') else 'C1']['jobs'][0]
    row=one(url,job,0,tag)
    put(d/(tag+'.json'),row)
    assert not row.get('error'),row.get('error')
    drain(d,None)
    return row
def checkroute(d,tag):
    chunks,outputs=(4,8) if arenas[0]=='p2048' else (1,128)
    steps=(chunks+outputs-1)*5
    counts=rpc('flush292',tag)
    assert sorted(counts)==[[0,steps],[1,steps]],counts
    ev=read(d/f'clock-{tag}.json')['events']
    scheduled=[x[-1]['step'] for x in ev if x[0]=='schedule']
    assert len(scheduled)==steps
    assert [x[0] for x in scheduled]==['prelude','core','core','core','coda']*(steps//5)
    for k in ('submit','consume'):assert [x[-1]['step'] for x in ev if x[0]==k]==scheduled,k
    assert len([x for x in ev if x[0]=='commit'])==outputs
    from collections import Counter
    methods=Counter(x[4]['method'] for x in ev if x[0]=='rpc')
    rows=[]
    for i in [0,1]:
        rec=read(d/f'worker-{tag}-{i}.json')
        assert [x['step'] for x in rec]==scheduled
        cores=[x for x in rec if x['step'][0]=='core' and not x['step'][4]]
        rows.append(dict(rank=i,decode_cores=len(cores),direct=sum(x['reuse'] for x in cores),regular=sum(not x['reuse'] for x in cores),
            graph=sum(g[2] for x in rec for g in x['graphs']),eager=sum(not g[2] for x in rec for g in x['graphs']),
            matches=sum(sum(x['match']) for x in cores),fused=sum(x['fused'] for x in rec),
            input_calls=sum(len(x['prep']) for x in rec),
            prep_ms=sum(p[2]-p[1] for x in rec for p in x['prep'])/1e6))
    put(d/f'paths-{tag}.json',dict(scheduled=len(scheduled),rpc=methods,workers=rows))
    note(d.name,tag,'steps',len(scheduled),dict(methods),'core reuse',[(x['direct'],x['matches'],x['decode_cores']) for x in rows])
    if arm!='A':
        if not methods.get('execute_loop_step') or not all(x['direct'] and x['matches'] and x['fused'] for x in rows):
            issues.append([d.name,tag,'B activation incomplete'])
def failstop(d,p):
    req(d,'healthy',dict(work['C1']['jobs'][0],max_tokens=4))
    assert not (d/'injected.json').exists()
    start=time.monotonic()
    from concurrent.futures import ThreadPoolExecutor
    pool=ThreadPoolExecutor(1)
    t=pool.submit(one,url,dict(work['C1']['jobs'][0],max_tokens=8),0,'trip')
    try:rc=p.wait(timeout=85)
    except sp.TimeoutExpired:rc=None
    elapsed=time.monotonic()-start
    row=t.result(timeout=8) if t.done() else None
    pool.shutdown(wait=False,cancel_futures=True)
    marker='Fused loop step failed on rank 1'
    lines=[x[:500] for x in (d/'engine.log').read_text(errors='replace').splitlines() if marker in x]
    left=idle(12)
    passed=rc is not None and len(lines)>0 and bool(row and row.get('error')) and not left and (d/'system-exit-1.json').exists() and (d/'injected.json').exists()
    put(d/'fail-stop.json',dict(exit_code=rc,seconds_to_exit=elapsed,marker=lines,request=row,remaining=left,passed=passed))
    note(d.name,'natural exit',rc,round(elapsed,2),'s','pass',passed)
    if not passed:issues.append([d.name,'failure propagation incomplete'])

def timers(d,cpus):
    issues_before=len(issues)
    rounds=[]
    if grid=='main':
        for j in range(1,9):run_wave(d,'warm-shapes',f'lead{j}',j)
    if arch=='h100' and 'Dynamic-C128' in arenas:
        for i in range(18):
            run_wave(d,'warm-dynamic-%02d'%i,'Dynamic-C128',0)
            if i%3==0:
                for j,key in enumerate(('Mixed-C8','Variable-C8'),1):run_wave(d,'warm-dynamic-%02d'%i,key,j)
    if arch=='h100':
        for i in range(6):
            run_wave(d,'warm-mixed-%02d'%i,'Mixed-C8',0)
    clean=0
    for i in range(2):
        hit=sum(run_wave(d,'warm-'+str(i),key,j) for j,key in enumerate(arenas))
        note(name,'warm',i,hit,'compile messages')
        rounds.append(hit)
        clean=0 if hit else clean+1
    required=2 if arch=='h100' else 1
    if clean<required:
        for i in range(10):
            hit=sum(run_wave(d,'extra-'+str(i),key,j) for j,key in enumerate(arenas))
            rounds.append(hit)
            clean=0 if hit else clean+1
            note(name,"extra warm",i,hit,"JIT warnings")
            if clean>=required:break
    put(d/'warmup.json',rounds)
    if clean<required:raise RuntimeError('JIT warnings still present at end of warmup')
    snap(d,'reset')
    mon=sp.Popen([sys.executable,'-B',str(here/'watch_kv.py'),str(d),str(cpus['observer'])])
    try:
        for i in range(120):
            if (d/'observer-ready.json').exists():break
            if mon.poll() is not None:raise RuntimeError('observer died')
            time.sleep(.1)
        for i in range(nruns):
            for j,key in enumerate(arenas):
                run_wave(d,'formal-'+str(i+1),key,j)
    finally:
        (d/'observer-stop').touch()
        mon.wait(timeout=10)
    snap(d,'end')
    put(d/'last-drain.json',drain(d,'last'))
    note(name,'review',issues[issues_before:])

def route(d):
    for j,key in enumerate(arenas):
        run_wave(d,'diag',key,j)
        counts=sorted(rpc('flush_routes292',key),key=lambda r:r['rank'])
        put(d/f'hits-{key}.json',counts)
        note(name,key,counts[0])
        if not counts[0]['total'] or {k:v for k,v in counts[0].items() if k!='rank'}!={k:v for k,v in counts[1].items() if k!='rank'}:
            raise RuntimeError(('rank disagreement',counts))
    snap(d,'end')
def profile(d):
    for i in range(3):req(d,f'warm{i}')
    req(d,'count');checkroute(d,'count')
    if test=='profile':
        params=dict(profile_prefix='p292ops',profiler_kwargs=dict(record_shapes=False,profile_memory=False,with_stack=False,with_flops=False))
        put(d/'start-profile.json',params)
        requests.post(url+'/start_profile',json=params,timeout=100).raise_for_status()
        try:req(d,'ops')
        finally:requests.post(url+'/stop_profile',timeout=360).raise_for_status()
        checkroute(d,'ops')
        traces=sorted((d/'profile').rglob('*.pt.trace.json.gz'))
        note(d.name,'traces',[(x.name,x.stat().st_size) for x in traces])
        assert len(traces)==2
    req(d,'proof');checkroute(d,'proof')
    snap(d,'end')

def main():
    put(out/'contract.json',dict(name=name,arm=arm,arch=arch,grid=grid,test=test,nruns=nruns,work={k:sha(work[k]) for k in arenas},config=plan,commit=read(src/'REVISION.json')))
    if test=='dry':
        argv,env=envargs(out,arm,diag,fail,{'service':[0,1]})
        note(name,argv);return
    with server(name) as (d,p,cpus):
        if test=='formal':timers(d,cpus)
        elif test=='logits':
            from logit292 import run
            run(d,url,work,drain,note)
            import staged292
            staged292.run(d,url,work,rpc,drain,note)
            import burst292
            burst292.run(d,url,work,rpc,drain,note)
            snap(d,'end')
        elif test=='route':route(d)
        elif test=='fail':failstop(d,p)
        elif test in ('proof','profile'):profile(d)
        else:raise RuntimeError('invalid diagnostic')
    put(out/'finished.json',dict(issues=issues,at=time.time()))
if __name__=='__main__':main()
