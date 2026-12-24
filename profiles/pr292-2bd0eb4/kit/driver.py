"""External ABBA driver. Runs on restored SSD only. No import of model code here."""
import os,time,sys,json,hashlib,subprocess as sp,signal,shlex,re,shutil,contextlib,traceback,socket
import importlib.metadata as md,importlib.util as iu
from pathlib import Path
from measure292 import put,read,wave,one,stats,sha,compare_tokens,requests,clock
here=Path(__file__).resolve().parent
root=here.parent
out=root/'out'
plan=read(here/'plan.json');work=read(here/'waves.json')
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
def checktrees():
    rev={}
    for key,name in zip('AB',['base','head']):
        p=root/'sources'/key
        rev[key]=dict(sha=execout('git','-C',p,'rev-parse','HEAD'),tree=execout('git','-C',p,'rev-parse','HEAD^{tree}'),
                  status=execout('git','-C',p,'status','--porcelain','--untracked-files=all'),path=str(p))
        assert rev[key]['sha']==plan[name] and rev[key]['tree']==plan['trees'][plan[name]] and not rev[key]['status']
    return rev
def cpu_split():
    allowed=sorted(os.sched_getaffinity(0))
    rows=execout('lscpu','-p=cpu,node,core,socket')
    by_node={};seen=set()
    for row in rows.splitlines():
        if row.startswith('#'):continue
        cpu,node,core,board=row.split(',')
        if int(cpu) in allowed and (board,core) not in seen:
            by_node.setdefault(node,[]).append(int(cpu));seen.add((board,core))
    devices=execout('nvidia-smi','--query-gpu=pci.bus_id','--format=csv,noheader').splitlines()
    near=[Path('/sys/bus/pci/devices',b[-12:].lower(),'numa_node').read_text().strip() for b in devices]
    cpus=by_node.get(near[0],[]) if len(set(near))==1 else []
    if not cpus:cpus=sorted(by_node.values(),key=len,reverse=True)[0]
    if len(cpus)<14:cpus=sum(by_node.values(),[])
    if len(cpus)<10:cpus=allowed
    assert len(cpus)>=7
    nc=5 if len(cpus)>=16 else 2
    return dict(allowed=allowed,physical=by_node,gpu_numa=near,service=cpus[:min(32,len(cpus)-nc-1)],client=cpus[-1-nc:-1],observer=cpus[-1],
        policy='One common CPU mask on both ranks. Linux default first touch. Client and observer on disjoint CPU sets.')
def preflight():
    assert sys.flags.optimize==0 and os.path.realpath(sys.executable).startswith(('/opt/','/usr/'))
    assert plan['order']==['A1','B1','B2','A2'] and '--distributed-executor-backend' not in plan['service_args']
    for n,w in work.items():assert sha(w)==plan['workloads'][n]['sha256']
    p=Path(iu.find_spec('vllm').origin).parent
    facts={k:digest(p/k) for k in plan['files']}
    vers={k:md.version(k) for k in ['torch','triton','transformers','vllm','requests','prometheus_client','numpy']}
    model=Path(plan['model'])
    weights={k:digest(model/k) for k in plan['model_pins']}
    cpus=cpu_split()
    data=dict(start=time.time(),gpus=gpus(),topology=tryout('nvidia-smi','topo','-m'),gpu_procs=processes(),cpu=cpus,
          numa=tryout('lscpu'),python=sys.version,executable=sys.executable,versions=vers,
          vllm_root=str(p),vllm_files=facts,model=weights,worktrees=checktrees(),
          disk=tryout('df','-h',out,model,'/dev/shm','/workspace'),
          perf_env={k:v for k,v in os.environ.items() if k in ('NCCL_P2P_DISABLE','NCCL_IB_DISABLE','VLLM_ATTENTION_BACKEND','OMP_NUM_THREADS','OMP_PROC_BIND','TORCH_CUDA_ARCH_LIST','TRITON_CACHE_DIR','VLLM_CACHE_ROOT','CUDA_MODULE_LOADING')})
    put(out/'environment.json',data)
    note("HOST",data['gpus'],vers,'bindings',cpus['service'],cpus['client'])
    assert vers['vllm']==plan['vllm_version'] and facts==plan['files'],[k for k,v in facts.items() if plan['files'][k]!=v]
    assert weights==plan['model_pins'] and not data['gpu_procs']
    assert len(data['gpus'].splitlines())==2 and all('H100 80GB HBM3' in line or 'H100 SXM' in line for line in data['gpus'].splitlines())
    assert 'NV' in data['topology']
    put(out/'contract.json',plan)
    shutil.copy2(here/'waves.json',out/'waves.json')
    shutil.copy2(here/'commands.sh',out/'commands.sh')
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    return data
def envargs(d,arm,diag,fail,cpus):
    src=root/'sources'/arm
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
        e.update(VLLM_PLUGINS='rlt,ab292',PR292_DIR=str(d),PR292_ARM=arm,PR292_FAIL=str(int(fail)))
        argv[argv.index('snap292.Snapshot')]='diag292.DiagnosticSnapshot'
        if not fail:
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
    assert ((msg in txt)==(arm=='B')),('missing/stray implicit executor marker',arm)
    cfg=json.loads(plan['service_args'][plan['service_args'].index('--compilation-config')+1])
    for x in info:
        assert x['async_sched'] and x['joined'] and x['cache_blocks']==3072
        assert x['layout']=={'passes':3,'variable':True,'shared':False} and x['cuda_arch']==[9,0]
        assert x['vllm']==plan['vllm_version'] and x['source'].startswith(str(root/'sources'/arm)+'/')
        assert x['param_numel']['torch.bfloat16']>0 and len(x['cache'])==96 and all(t['dtype']=='torch.bfloat16' and t['size'] for t in x['cache'])
        assert x['diagnostic_loaded']==diag and x['nan_check']
        assert ('LoopMultiprocExecutor' in x['executor'])==(arm=='B'),x['executor']
        assert x['full']==cfg['decode_cudagraph_capture_request_sizes'] and x['piece']==cfg['prefill_cudagraph_capture_token_sizes']
        assert x['graphs']==5*(len(x['full'])+len(x['piece'])) and all(z[3] for z in x['graph_handles'])
    if (out/'A1'/'startup.json').exists():
        for x,y in zip(info,read(out/'A1'/'startup.json')):
            for k in ['rank','cpus','mem_nodes','uuid','cache_blocks','graphs','full','piece','param_numel','cache','kv_groups','vllm','torch','cuda']:
                assert x[k]==y[k],('changed',k)
@contextlib.contextmanager
def server(name):
    arm=name[0] if name in plan['order'] else name[-1]
    diag=name not in plan['order'];fail=name.startswith('fail-')
    d=out/name;d.mkdir()
    assert checktrees()==host['worktrees'] and gpus()==host['gpus'] and not idle(10)
    argv,env=envargs(d,arm,diag,fail,host['cpu'])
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
        yield d,p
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
        put(d/'shutdown.json',dict(at=time.time(),rc=p.returncode,natural_exit=natural,remaining=left,worktrees=checktrees()))
        note(name,'closed',p.returncode,'gpu processes',left or 'none')
        if left:raise RuntimeError('GPU processes remain')
        shutil.rmtree(d/'prom')
def run_wave(d,stage,name,j):
    pd=d/stage;pd.mkdir(exist_ok=True)
    log=d/'engine.log'; start=log.stat().st_size
    w=work[name]
    tag=d.name+stage.replace('-','')+str(j)
    stamp=time.time_ns()
    rows=wave(url,w,tag)
    summ=stats(rows)
    end=time.time_ns()
    file=pd/(name+'.json')
    put(file,dict(name=name,stage=stage,work_sha=sha(w),http=summ,raw=rows,begin_unix_ns=stamp,end_unix_ns=end))
    check=drain(pd,name if stage=='formal' else None)
    with log.open('rb') as f:
        f.seek(start); txt=f.read().decode(errors='replace');stop=f.tell()
    jit=[x[:512] for x in txt.splitlines() if re.search(r'during inference:|autotuning for|capturing CUDA graph|compiling .*graph',x,re.I)]
    put(pd/(name+'-drain.json'),dict(values=check,byte_range=[start,stop],jit=jit))
    if stage=='formal':
        note(d.name,name,round(summ['output_tps'],2),'tok/s',summ['complete'],'requests',summ['failed'],'failed',len(jit),'jit')
        if jit or summ['failed'] or summ['missing_metrics'] or check.get('vllm:corrupted_requests_total',0):
            issues.append([d.name,name,'review',len(jit),summ['failed'],summ['missing_metrics']])
    elif summ['failed']:raise RuntimeError(('warm failure',name,[r['error'] for r in rows if 'error' in r][:2]))
    return len(jit)
def timed(d):
    for i in range(2):
        n=sum(run_wave(d,'warm-'+str(i),name,j) for j,name in enumerate(work))
        note(d.name,'all-shape warm',i+1,'jit',n)
    counts=[]
    for i in range(18):
        hits=sum(run_wave(d,'warm-extra%02d'%i,name,j) for j,name in enumerate(work)
            if name=='Dynamic-C128' or (i%3==0 and name in ('Mixed-C8','Variable-C8')))
        counts.append(hits)
        if (i+1)%6==0:note(d.name,'extra warm',i+1,counts[-6:])
    clean=0
    for i in range(12):
        n=sum(run_wave(d,'warm-gate%02d'%i,name,j) for j,name in enumerate(work))
        clean=0 if n else clean+1
        note(d.name,'warm gate',i+1,'jit',n,'clean',clean)
        if clean>=2:break
    if clean<2:raise RuntimeError('warmup failed two clean rounds')
    snap(d,'reset')
    drain(d,'before')
    obs=sp.Popen([sys.executable,'-B',here/'watch_kv.py',d,str(host['cpu']['observer'])])
    try:
        for _ in range(200):
            if (d/'observer-ready.json').exists() or obs.poll() is not None:break
            time.sleep(.05)
        assert (d/'observer-ready.json').exists() and read(d/'observer-ready.json')['bound']
        for j,name in enumerate(work):
            run_wave(d,'formal',name,j)
    finally:
        (d/'observer-stop').touch()
        obs.wait(timeout=5)
    snap(d,'end')
    put(d/'drained.json',drain(d,'after'))
def req(d,tag,job=None):
    job=job or work['C1']['jobs'][0]
    row=one(url,job,0,tag)
    put(d/(tag+'.json'),row)
    assert not row.get('error'),row.get('error')
    drain(d,None)
    return row
def checkroute(d,tag):
    counts=rpc('flush292',tag)
    assert sorted(counts)==[[0,640],[1,640]],counts
    ev=read(d/f'clock-{tag}.json')['events']
    scheduled=[x[-1]['step'] for x in ev if x[0]=='schedule']
    assert len(scheduled)==640
    assert [x[0] for x in scheduled]==['prelude','core','core','core','coda']*128
    for k in ('submit','consume'):assert [x[-1]['step'] for x in ev if x[0]==k]==scheduled,k
    assert len([x for x in ev if x[0]=='commit'])==128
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
    if d.name.endswith('B'):
        if not methods.get('execute_loop_step') or not all(x['direct'] and x['matches'] and x['fused'] for x in rows):
            issues.append([d.name,tag,'B activation incomplete'])
def forks(d):
    candidates=read(out/'tokens.json')
    goals={};fixed=[]
    for j,(name,w) in enumerate(work.items()):
        for z in candidates[name]['targets']:
            i=z['i']; job=w['jobs'][i]
            pos=len(job['prompt'])-1+z['at0']
            goals[f'p292fork{j}r{i:03}']=goals[f'p292fixed{j}r{i:03}']=pos
            fixed.append((j,i,dict(job,prompt=job['prompt']+z['prefix'],max_tokens=1)))
    (d/'logits').mkdir()
    put(d/'targets.json',goals)
    for j,(name,w) in enumerate(work.items()):
        if not candidates[name]['targets']:continue
        rows=wave(url,w,'fork'+str(j));put(d/f'fork-{name}.json',rows)
        drain(d,None)
    data=[]
    for j,i,job in fixed:
        data.append(dict(work=list(work)[j],i=i,row=one(url,job,i,'fixed'+str(j))))
    put(d/'fixed-history.json',data)
    drain(d,None);note(d.name,'fork targets',len(fixed))
def diag(d):
    for i in range(5):req(d,f'warm{i}')
    req(d,'count');checkroute(d,'count')
    params=dict(profile_prefix='p292ops',profiler_kwargs=dict(record_shapes=False,profile_memory=False,with_stack=False,with_flops=False))
    put(d/'start-profile.json',params)
    requests.post(url+'/start_profile',json=params,timeout=100).raise_for_status()
    try:
        req(d,'ops')
    finally:
        requests.post(url+'/stop_profile',timeout=360).raise_for_status()
    checkroute(d,'ops')
    traces=sorted((d/'profile').rglob('*.pt.trace.json.gz'))
    note(d.name,'traces',[(x.name,x.stat().st_size) for x in traces])
    assert len(traces)==2
    req(d,'proof');checkroute(d,'proof')
    forks(d)
    snap(d,'end')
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
def main():
    global host
    if not (out/'environment.json').exists():
        host=preflight()
    else:
        host=read(out/'environment.json')
        assert read(out/'contract.json')==plan and not processes()
    done=out/'complete'
    assert not done.exists()
    for name in plan['order']+plan['diagnostics']:
        d=out/name
        if d.exists():
            if (d/'finished').exists():
                note(name,'completed previously. Keeping original results.')
                continue
            raise RuntimeError(f'{name} has unfinished evidence. Inspect before continuing.')
        if name=='diag-A' and not (out/'tokens.json').exists():
            t=compare_tokens(out,work,plan['pairs']+plan['repeat_pairs']);put(out/'tokens.json',t)
            note('forks',[(k,len(v['targets'])) for k,v in t.items()])
        with server(name) as (d,p):
            os.sched_setaffinity(0,host['cpu']['client'])
            try:
                if name in plan['order']:timed(d)
                elif name=='fail-B':failstop(d,p)
                else:diag(d)
            finally:os.sched_setaffinity(0,host['cpu']['allowed'])
        (d/'finished').touch()
    put(out/'setup.json',dict(services=[read(out/n/'service.json') for n in plan['order']+plan['diagnostics']],
         ended=time.time(),issues=issues,worktrees=checktrees(),gpu_processes=idle(5)))
    done.touch()
    note('complete','flags',issues)
if __name__=='__main__':main()
