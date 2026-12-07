"""Replay shared token IDs over the streaming API and retain each measured arrival."""
import concurrent.futures as cf
import hashlib, json, statistics, sys, threading, time, traceback
from pathlib import Path
import requests

arm=sys.argv[1]
root=Path(arm)
url='http://'+(root/'endpoint').read_text().strip()
old=json.loads(Path('inputs.json').read_text())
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
