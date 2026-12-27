"""PR292 closed-loop HTTP client. No server imports, engine instrumentation or event splitting."""
import concurrent.futures as cf
import hashlib, json, math, time, threading
from pathlib import Path
import requests
clock=time.monotonic_ns

def read(p):
    return json.loads(Path(p).read_bytes())

def sha(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def put(p, x):
    with Path(p).open('x') as f:
        json.dump(x,f,allow_nan=False,separators=(',',':'))
        f.write('\n')

def quant(v,q):
    if not v: return None
    xs=sorted(v); u=(len(xs)-1)*q
    return xs[int(u)]+(xs[math.ceil(u)]-xs[int(u)])*(u-int(u))

def fail_number(x):
    raise ValueError('nonfinite JSON: '+x)

def one(url,job,k,tag,gate=None,ready=None):
    rid=f'p292{tag}r{k:03}'
    r={'request_id':rid,'index':k,'budget':job['max_tokens'],'prompt':len(job['prompt']),
       'ids':[],'events':[],'finish':None,'done':False,'http':None}
    if gate: gate.wait(timeout=60)
    r['start']=clock()
    try:
        with requests.post(url+'/v1/completions',headers={'X-Request-Id':rid},
                json=dict(job,request_id=rid),stream=True,timeout=(12,180)) as res:
            r['http']=res.status_code
            if not res.ok:raise RuntimeError(f'HTTP {res.status_code} '+res.text[:350])
            for line in res.iter_lines(chunk_size=None):
                if not line.startswith(b'data:'):continue
                value=line[5:].strip()
                if value==b'[DONE]':
                    r['done']=True
                    break
                item=json.loads(value,parse_constant=fail_number)
                if 'error' in item:raise RuntimeError(str(item['error'])[:350])
                if 'id' in item:
                    if r.setdefault('response_id',item['id'])!=item['id']:raise ValueError('changed response ID')
                for choice in item['choices']:
                    if choice.get('index',0)!=0:raise ValueError('choice index')
                    ids=choice.get('token_ids')
                    if ids:
                        r['events'].append((clock(),len(ids)))
                        r['ids'].extend(ids)
                        if ready is not None and len(r['ids'])==len(ids):
                            ready.set()
                    if choice.get('finish_reason') is not None:
                        if r['finish'] is not None:raise ValueError('two finish events')
                        r['finish']=choice['finish_reason']
        if not r['done'] or r['finish']!='length':raise ValueError(('unexpected end',r['done'],r['finish']))
        if len(r['ids'])!=r['budget'] or not all(type(x)==int and x>=0 for x in r['ids']):raise ValueError('length/token IDs')
    except Exception as exc:
        r['error']=repr(exc)[:500]
    r['end']=clock()
    return r

def wave(url,w,tag):
    jobs=w['jobs'];n=w['concurrency']
    if w['kind']=='stagger':
        results=[]
        with cf.ThreadPoolExecutor(max_workers=n) as ex:
            for q in range(w.get('repeat',1)):
                ready=[threading.Event() for _ in jobs[:-1]]
                gate=threading.Barrier(len(ready))
                b=q*len(jobs)
                futures=[ex.submit(one,url,jobs[i],b+i,tag,gate,e) for i,e in enumerate(ready)]
                for e in ready:
                    if not e.wait(30): raise RuntimeError('no leader token')
                futures.append(ex.submit(one,url,jobs[-1],b+len(ready),tag))
                results.extend(f.result() for f in futures)
        return results
    gate=threading.Barrier(len(jobs)) if w['kind']=='barrier' else None
    assert gate is None or n==len(jobs)
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda i:one(url,jobs[i],i,tag,gate),range(len(jobs))))

def stats(rows):
    assert len({r['request_id'] for r in rows})==len(rows)
    wall=(max(r['end'] for r in rows)-min(r['start'] for r in rows))/1e9
    valid=[r for r in rows if not r.get('error')]
    n=sum(len(r['ids']) for r in valid)
    columns={k:[] for k in ('ttft','tpot','itl','e2e','first_gap')}
    merged=0
    for r in valid:
        ev=r['events']
        assert r['done'] and r['budget']==len(r['ids'])==sum(k for _,k in ev)
        assert r['start']<=ev[0][0]<=ev[-1][0]<=r['end']
        columns['ttft'].append((ev[0][0]-r['start'])/1e6)
        columns['e2e'].append((r['end']-r['start'])/1e6)
        if len(r['ids'])>1:
            columns['tpot'].append((ev[-1][0]-ev[0][0])/1e6/(len(r['ids'])-1))
        if any(k!=1 for _,k in ev):
            merged+=1
        else:
            gaps=[(b[0]-a[0])/1e6 for a,b in zip(ev,ev[1:])]
            columns['itl']+=gaps
            if gaps:columns['first_gap'].append(gaps[0])
    summary=dict(requests=len(rows),complete=len(valid),failed=len(rows)-len(valid),output_tokens=n,
            output_tps=n/wall,completed_rps=len(valid)/wall,wall_s=wall,
            merged_requests=merged,itl_requests=len(valid)-merged,itl_intervals=len(columns['itl']))
    for k,v in columns.items():
        for q in (50,95,99):summary[k+f'_p{q}_ms']=quant(v,q/100)
    summary['missing_metrics']=[k for k,v in summary.items() if v is None]
    return summary

def compare_tokens(root,work,pairs):
    cases={}
    for name in work:
        data={s:read(root/s/'formal'/(name+'.json'))['raw'] for s in ['A1','B1','B2','A2']}
        n=len(data['A1']); assert all(len(rows)==n for rows in data.values())
        pairrows=[]; forks=[]; targets=[]
        for l,r in pairs:
            counts={'pair':l+':'+r,'same':0,'different':0,'error':0}
            for i,(x,y) in enumerate(zip(data[l],data[r])):
                assert x['index']==y['index']==i and x['budget']==y['budget']
                if x.get('error') or y.get('error'):
                    counts['error']+=1; continue
                if x['ids']==y['ids']:
                    counts['same']+=1;continue
                counts['different']+=1
                z=next(j for j,(a,b) in enumerate(zip(x['ids'],y['ids'])) if a!=b)
                forks.append(dict(left=l,right=r,i=i,at0=z,token_left=x['ids'][z],token_right=y['ids'][z],
                    prefix_sha=sha(x['ids'][:z]),history_len=x['prompt']+z))
            pairrows.append(counts)
        for i in range(n):
            if any(data[k][i].get('error') for k in data):continue
            a,b,d,c=(data[k][i]['ids'] for k in ('A1','B1','B2','A2'))
            zs=[x['at0'] for x in forks if x['i']==i]
            if not zs:continue
            t=min(zs)
            targets.append(dict(i=i,at0=t,tokens=[a[t],b[t],c[t],d[t]],prefix=a[:t],
                                stable_fork=a[t]==c[t] and b[t]==d[t] and a[t]!=b[t],
                                stable_sequence=a==c and b==d and a!=b))
        cases[name]=dict(pairs=pairrows,forks=forks,targets=targets)
    return cases
