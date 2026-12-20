"""C1 supplement only. Original code and launch arguments are frozen in plans/."""
import argparse, json, os, time, sys, subprocess, traceback
from types import SimpleNamespace
from pathlib import Path

import requests
import series as s
from series import rt, community, read, write, rpc, wait_drain

KEYS = ["W1-c1-n8", "W3-c1-n8"]
ARMS = ["F", "G2"]
MODES = ["ops", "full"]


def options(mode):
    assert mode in MODES
    return dict(record_shapes=mode == 'full', profile_memory=mode == 'full',
                with_stack=mode == 'full', with_flops=False)


def jobs(smoke=False):
    for phase in (["audit"] if smoke else ["main", "audit"]):
        for arm in ARMS:
            c = next(x for x in s.jobs() if x['arm']==arm and x['phase']==phase)
            c.update(torch_profile=phase=="audit",trace_c1=phase=="audit",names=[],community=False)
            rt.verify_tree(rt.source_kind(c))
            if phase=="main":
                assert rt.command(c, 0)[1:-1]==read(rt.ROOT/'plans'/f'main-{arm}.json')[1:-1]
            if smoke:
                c.update(model='/model',capacity=512,maxlen=640,chunk=256,nmax=8,
                         sizes=[1,2,4,8],pieces=[16,32,64,72,128,136,192,256])
                c['extra'][-1]=json.dumps({'rlt_prefill_capacities':s.FULL[:4]})
            yield c


def prepare(model, out, smoke):
    import numpy as np
    import random
    from vllm.benchmarks.datasets import get_samples
    from vllm.tokenizers import get_tokenizer
    p=community.parser()
    tok=get_tokenizer(model,tokenizer_mode='inkling')
    for key in KEYS:
        args,_=community.cli_audit(p,key,'http://localhost:8020',model,'F',0,'out')
        random.seed(0)
        np.random.seed(0)
        xs=get_samples(args,tok)
        prompts=[x.prompt for x in xs]
        ids=[tok(x,add_special_tokens=False).input_ids if isinstance(x,str) else x for x in prompts]
        pin=s.INPUTS[key]
        assert community.digest(prompts)==pin['text_sha']
        assert community.digest(ids)==pin['sha256']
        assert len(xs)==8 and list(map(len,ids))==pin['input_lens']
        write(out/(key+'.json'),dict(key=key,digest=pin['sha256'],prompt=prompts[0],ids=ids[0],
              cap=8 if smoke else 128))
        print('FROZEN',key,len(ids[0]),pin['sha256'],flush=True)


def clean(folder,url,model,arm):
    community.CASES={k:community.CASES[k] for k in KEYS}
    community.run(folder,url,model,arm)
    records=[json.loads(v) for v in (folder/'community.jsonl').read_text().splitlines()]
    assert len(records)==6 and all(not r['failed'] and not r['invalid'] for r in records)


def stream(url, data, rid, file):
    payload=dict(model="inkling",prompt=data['prompt'],max_tokens=data['cap'],
                 temperature=0,ignore_eos=True,repetition_penalty=1.0,logprobs=None,
                 stream=True,stream_options=dict(include_usage=True),request_id=rid)
    start=time.time_ns()
    messages=[]
    with requests.post(url+'/v1/completions',json=payload,headers={'X-Request-Id':rid},
                       stream=True,timeout=(8,210)) as r:
        if not r.ok: raise RuntimeError((r.status_code, r.text[:700]))
        for line in r.iter_lines(chunk_size=None):
            if not line.startswith(b'data: '):continue
            if line==b'data: [DONE]':break
            messages.append([time.time_ns(),json.loads(line[6:])])
        else:raise ValueError('partial stream')
    end=time.time_ns()
    usage=next(m['usage'] for _,m in messages if m.get('usage'))
    write(file,dict(request=payload,start=start,end=end,events=messages,usage=usage))
    assert usage['prompt_tokens']==len(data['ids']) and usage['completion_tokens']==data['cap'], usage


def capture(c,d,url,inputs,smoke):
    ranks=rpc(url,'qualify_info')
    write(d/'ranks.json',ranks)
    assert sorted(r['rank'] for r in ranks)==[0,1]
    assert all(r['joined'] and r['async_sched'] and r['npasses']==3 and r['varloop'] and not r['share']
               and r['blocks']==c['capacity'] and r['graph_count']==5*(len(c['sizes'])+len(c['pieces'])+
               len(json.loads(c['extra'][-1])['rlt_prefill_capacities'])) for r in ranks)
    for key in KEYS[:1 if smoke else 2]:
        data=read(inputs/(key+'.json'))
        for i in range(2 if smoke else 8):
            stream(url,data,f"cw{key[:2]}{i}",d/f"warm-{key}-{i}.json")
        wait_drain(url)
        for mode in MODES:
            prefix=key[:2]+mode
            rid='p4trace'+prefix
            loc=d/prefix
            loc.mkdir()
            params=dict(profile_prefix=prefix,profiler_kwargs=options(mode))
            write(loc/'start.json',params)
            print('START TRACE',c['arm'],prefix,flush=True)
            before=set((d/'profile').rglob('*.pt.trace.json.gz'))
            requests.post(url+'/start_profile',json=params,timeout=90).raise_for_status()
            try:
                stream(url,data,rid,loc/'request.json')
            finally:
                t=time.monotonic()
                requests.post(url+'/stop_profile',timeout=360).raise_for_status()
                export=time.monotonic()-t
            wait_drain(url)
            trace=set((d/'profile').rglob('*.pt.trace.json.gz'))-before
            assert len(trace)==2, trace
            for p in trace:
                p.rename(loc/p.name)
            clocks=list(d.glob('clock-*'+rid+'*.json'))
            assert len(clocks)==1,clocks
            clocks[0].rename(loc/'clock.json')
            write(loc/'context.json',dict(arm=c['arm'],mode=mode,key=key,chunk=c['chunk'],
                                          prompt=len(data['ids']),cap=data['cap'],export_s=export))
            print('EXPORTED',prefix,round(export,2),flush=True)
            subprocess.run([sys.executable,'-B',str(s.HERE/'inspect_c1.py'),str(loc)],check=True,timeout=360)
            s.metrics(url,d,prefix)


def dry():
    cfg=list(jobs())
    assert len(cfg)==4
    for c in cfg:
        cmd=rt.command(c,0)
        assert c['trace_c1']==('c1worker.Worker' in cmd)==('c1clock.Async' in cmd)
        assert '--profiler-config' not in cmd
    print('Matched both prior F/G2 main commands. 12 unprofiled windows + 8 captures, 16 device files.')
    print(json.dumps([dict(config=c,cmd=rt.command(c,0)) for c in cfg]))


def run(out,smoke,selector):
    out.mkdir(exist_ok=False,parents=True)
    inputs=out/'frozen'
    inputs.mkdir()
    cfg=[c for c in jobs(smoke) if selector=='all' or selector==c['label']]
    assert cfg
    if not smoke:
        (out/'topology.txt').write_text(rt.preflight(SimpleNamespace(devices='0,1',tp=2),cfg))
    write(out/'plan.json',cfg)
    subprocess.run([sys.executable,'-B',__file__,'freeze',cfg[0]['model'],str(inputs),str(int(smoke))],
                   env=dict(os.environ,VLLM_PLUGINS=""),check=True,timeout=120)
    for c in cfg:
        d=out/c['label']
        d.mkdir()
        write(d/'config.json',c)
        st={'label':c['label'],'start':time.time()}
        print('START SERVER',c['label'],flush=True)
        try:
            rt.idle('0,1',60)
            with rt.server(c,d,d,st) as url:
                if not smoke:
                    info=s.resources(c,d)
                    assert info['reported_kv_tokens']==[13919]
                if c['trace_c1']:
                    capture(c,d,url,inputs,smoke)
                else:
                    with (d/'bench.log').open('xb') as log:
                        subprocess.run([sys.executable,'-uB',__file__,'clean',str(d),url,c['model'],c['arm']],
                                       env=dict(os.environ,VLLM_PLUGINS=""),stdout=log,stderr=subprocess.STDOUT,
                                       timeout=600,check=True)
                    print('BENCH COMPLETE',c['arm'],flush=True)
            assert st['exit']==0,st
        finally:
            write(d/'status.json',st)
    rt.idle('0,1',50)
    print('CAPTURES COMPLETE',selector,flush=True)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='dry':dry()
    elif op=='freeze':prepare(sys.argv[2],Path(sys.argv[3]),bool(int(sys.argv[4])))
    elif op=='clean':clean(Path(sys.argv[2]),*sys.argv[3:])
    elif op in ('run','smoke'):run(Path(sys.argv[2]).resolve(),op=='smoke',sys.argv[3] if len(sys.argv)>3 else 'all')
    else:raise SystemExit(2)
