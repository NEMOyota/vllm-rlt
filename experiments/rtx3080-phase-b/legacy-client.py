"""Replay shared token IDs over the streaming API and retain each measured arrival."""
import concurrent.futures as cf
import hashlib, json, statistics, sys, threading, time, traceback
from pathlib import Path
import requests

arm=sys.argv[1]
root=Path(arm)
url='http://'+(root/'endpoint').read_text().strip()
old=json.load(open('inputs.json'))
def prompt(j,n):
    row=old['256'][j%4]
    offset=(j//4)*13
    return ((row[offset:]+row[:offset])*(1+n//len(row)))[:n]
def req(tag,j,ids,out,stream,barrier=None):
    body=dict(model='inkling',prompt=ids,max_tokens=out,temperature=0,ignore_eos=True,return_token_ids=True,request_id=tag+'s'+str(j),stream=stream)
    if barrier:barrier.wait(timeout=25)
    t0=time.perf_counter()
    if not stream:
        body.update(logprobs=3,return_tokens_as_token_ids=True)
        resp=requests.post(url+'/v1/completions',json=body,timeout=(8,450));resp.raise_for_status()
        q=resp.json()['choices'][0]; assert len(q['token_ids'])==out
        return dict(ids=q['token_ids'],top3=q['logprobs']['top_logprobs'])
    body['stream_interval']=1
    arrives=[];outids=[];completed=False
    with requests.post(url+'/v1/completions',json=body,stream=True,timeout=(10,450)) as resp:
        resp.raise_for_status()
        for b in resp.iter_lines(chunk_size=1):
            if not b.startswith(b'data: '):continue
            if b==b'data: [DONE]':completed=True;break
            for choice in json.loads(b[6:])['choices']:
                if ids0:=choice.get('token_ids'):
                    arrives.append([time.perf_counter(),len(ids0)]);outids+=ids0
    assert completed and len(outids)==out
    return dict(t0=t0,arrives=arrives,ids=outids)
def burst(tag,ins,outs,held=False,stream=True):
    if held:requests.post(url+'/pause',params=dict(mode='keep',clear_cache='false'),timeout=30).raise_for_status()
    n=len(ins);barrier=threading.Barrier(n) if not held else None
    with cf.ThreadPoolExecutor(n) as pool:
        jobs=[]
        try:
            for j,(p,o) in enumerate(zip(ins,outs)):
                jobs.append(pool.submit(req,tag,j,p,o,stream,barrier))
                if held:time.sleep(.055)
            if held:time.sleep(.30)
        finally:
            if held:requests.post(url+'/resume',timeout=30).raise_for_status()
        return [f.result() for f in jobs]
def write(n,data): (root/n).write_text(json.dumps(data))
def rpc(method,args):
    r=requests.post(url+'/collective_rpc',json=dict(method=method,args=args,timeout=120),timeout=140)
    r.raise_for_status();return r.json()
def checked(name,func):
    try:func()
    except Exception:
        with (root/'errors.log').open('a') as f: print(name,traceback.format_exc(),file=f)
        if not requests.get(url+'/health',timeout=5).ok:raise
def smoke():
    result=burst('mtsmoke',[old['32'][0]],[8],stream=False)
    write('smoke.json',result)
def correctness(strict=False):
    key='strict' if strict else 'audit'
    def run():
        write(key+'-start.json',rpc('audit_start',[key]))
        values={}
        try:
            for tag,ins,outs in [
                ('mtsolo',[old['32'][3]],[8]),('mtsolob',[old['32'][3]],[8]),
                ('mtb32',[old['32'][3],old['32'][1],old['32'][2],old['32'][0]],[8]*4),
                ('mtb1',[old['32'][3],old['32'][1][:1],old['32'][2][:1],old['32'][0]],[8]*4),
                ('mtchunk',[prompt(0,1025),prompt(1,127)],[3,3])
            ]:
                if tag=='mtchunk' and arm.endswith(('short','mini')):continue
                values[tag]=burst(tag,ins,outs,held=True,stream=False)
            p=old['32'][3]+values['mtsolo'][0]['ids'][:4]
            values['mtforce']=burst('mtforce',[p],[1],held=True,stream=False)
            write(key+'-tokens.json',values)
        finally:write(key+'-stop.json',rpc('audit_stop',[]))
    checked(key,run)
def cancel():
    metric=lambda:requests.get(url+'/metrics',timeout=15).text
    (root/'before-cancel.prom').write_text(metric())
    with requests.post(url+'/v1/completions',json=dict(model='inkling',prompt=prompt(3,128),max_tokens=512,temperature=0,ignore_eos=True,stream=True,stream_interval=1),stream=True,timeout=90) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if line.startswith(b'data: ') and b'choices' in line:break
    time.sleep(1)
    recovered=[]
    for j in range(12):
        recovered+=burst('mtreuse'+str(j),[old['32'][3]],[4],stream=False)
    write('reuse.json',recovered)
    (root/'after-cancel.prom').write_text(metric())
def perf():
    base=arm in ('n4','p4','n2','p2')
    forms=[(128,128,1),(128,128,4),(1024,128,4),(4096,128,1),(128,128,8),(128,128,16),(1024,128,1),(1024,128,8),(1024,128,16),(4096,128,4),(4096,128,8),(1024,512,4),(1024,512,8),(0,0,8)]
    if not base:forms=[(128,128,1),(128,128,4),(1024,128,4),(128,128,8),(0,0,8)]
    if arm.endswith('short'):forms=[(128,128,1),(128,128,4)]
    if arm.endswith('mini'):forms=[(128,128,1),(128,64,4)]
    if arm.endswith('solo'):forms=[(128,128,1),(1024,128,4),(4096,128,1)]
    with (root/'perf.jsonl').open('a',buffering=1) as log:
        for idx,(n,out,c) in enumerate(forms):
            if n:
                ins=[prompt(j,n) for j in range(c)];outs=[out]*c
            else:
                ins=[prompt(j,z) for j,z in enumerate((32,128,256,511,512,1023,1025,4096))]
                outs=[8,32,24,16,48,32,64,128]
            # First unmeasured full burst warms computation, transport and all request slots.
            for repeat in (-1,0,1,2):
                label=f'mtw{idx}r{repeat+1}'
                stamp=time.time()
                res=burst(label,ins,outs)
                record=dict(shape=[n,out,c],input_lengths=list(map(len,ins)),outputs=outs,repeat=repeat,start_wall=stamp,end_wall=time.time(),requests=res)
                print(json.dumps(record,separators=(',',':')),file=log)
            print('finished',n,out,c,flush=True)
def profile():
    for path in ('/start_profile','/stop_profile'):
        if path=='/stop_profile':burst('mtprof',[old['32'][0]],[8],stream=False)
        rr=requests.post(url+path,timeout=150);rr.raise_for_status()
smoke()
if arm=='n2causal':
    from divergence_replay import replay as replay_forks
    checked('divergence-replay',lambda:replay_forks(root,url,2))
    from degree_client import replay as degree_replay
    checked('degree_probe',lambda:degree_replay(root,url))
    from attn_client import replay
    replay(root,url)
    sys.exit(0)
if arm in ('p4','p2','p2unfixed','p4unfixed'):
    write('chunk-smoke.json',burst('mtlong',[prompt(0,1025),prompt(1,127)],[3,3],held=True,stream=False))
if arm.endswith('unfixed'):
    sys.exit(0)
if arm.endswith(('solo','short','mini')):
    correctness()
    perf()
    sys.exit(0)
if 'graph' not in arm:
    correctness()
else:
    def graph_run():
        if arm.startswith('p'):rpc('graph_meter',['on'])
        try:
            write('graph-repeat.json',[burst('mtgraph'+str(i),[old['32'][3]],[24],stream=False) for i in range(3)])
            write('graph-held.json',burst('mtgraphheld',[old['32'][i] for i in (3,1,2,0)],[24]*4,held=True,stream=False))
        finally:
            if arm.startswith('p'):rpc('graph_meter',['off'])
    checked('graph-meter',graph_run)
checked('cancellation',cancel)
checked('performance',perf)
if arm in ('n4','p4','n2','p2','p4graph','n4graph','n2graph','p2graph'):checked('profile',profile)
def timing():
    rpc('meter_switch',['on'])
    try:write('timing-tokens.json',burst('mttimed',[old['32'][3]],[8],stream=False))
    finally:rpc('meter_switch',['off'])
def public_trace():
    rpc('public_trace',['on'])
    try:burst('mtpublic',[old['32'][0]],[8],stream=False)
    finally:rpc('public_trace',['off'])
if arm in ('p4','n2','p2'):
    checked('timing',timing)
    checked('public-rank-trace',public_trace)
if arm=='p2':
    from degree_client import replay as degree_replay
    checked('degree_probe',lambda:degree_replay(root,url))
if arm in ('n2','p2'):correctness(True)
if arm=='p2':
    from attn_client import replay
    checked('attn-res-intervention',lambda:replay(root,url))
(root/'end.prom').write_text(requests.get(url+'/metrics',timeout=20).text)
