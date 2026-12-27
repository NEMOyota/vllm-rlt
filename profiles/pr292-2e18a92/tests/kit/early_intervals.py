"""Describe where the large client gaps occur. Never assign device times to HTTP events.

For held C128 controls join a generated token to the Coda group for its token position.
Record whether a prefill row appeared in any scheduled group since this request's previous
sample. A group index is an order relation, not a GPU timestamp. For formal windows there is
no runner probe. Only HTTP fields can be used there.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,tarfile,statistics
from collect import save,quant

def read(t,name):
    return json.load(t.extractfile(name))

def coda(seq,rows):
    counts=Counter()
    flags=[]
    sig={}
    for i,x in enumerate(seq):
        flags.append(any(r[3] for r in x["rows"]))
        if x["op"]!="coda":
            continue
        for who,start,count,p in x["rows"]:
            ix=start+count-rows[who]["prompt"]
            if ix>=0:
                assert ix==counts[who]
                counts[who]+=1
                sig[who,ix]=i
    for r in rows:
        assert counts[r["index"]]==len(r["ids"])
    return flags,sig

def analyze(job,mode,tag,raw):
    last_first=max(r['events'][0][0]for r in raw)
    edges=[]
    for r in raw:
        if any(n!=1 for _,n in r["events"]):
            continue
        for k,((a,_),(b,_)) in enumerate(zip(r["events"],r["events"][1:]),1):
            edges.append(((b-a)/1e6,k,r["index"],a<last_first,b<=last_first))
    return edges

def reduce_one(arm,job,mode,tag,edges,physical=None):
    n=len(edges)
    limit=quant([x[0] for x in edges],.95)
    out=dict(arm=arm,job=job,mode=mode,tag=tag,count=n,itl95=limit)
    groups={"first":lambda e:e[1]==1,
            "gaps2_4":lambda e:2<=e[1]<=4,
            "gaps5_plus":lambda e:e[1]>=5,
            "began_before_last_first":lambda e:e[3],
            "began_after_last_first":lambda e:not e[3]}
    if physical:
        # Only the diagnostic has both Coda indices and unmerged token counts.
        flags,sig=physical
        def shared(e):
            _,k,w,*_=e
            return any(flags[sig[w,k-1]+1:sig[w,k]+1])
        groups.update(has_p_in_step_range=shared,without_p=lambda e:not shared(e))
    tail=[e for e in edges if e[0]>=limit]
    out["tail"]=len(tail)
    for key,fn in groups.items():
        data=[e[0] for e in edges if fn(e)]
        out[key+"_n"]=len(data)
        out[key+"_p95"]=quant(data,.95)
        out[key+"_tail"]=sum(fn(e) for e in tail)
    return out

def combine(dest,rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['job'],r["mode"]].append(r)
    total=[]
    for (job,mode),subset in sorted(groups.items()):
        assert len(subset)==3
        out=dict(job=job,mode=mode)
        for k in subset[0]:
            if k in ("job","mode","tag","arm"):
                continue
            values=[r[k] for r in subset]
            out[k]=statistics.median(values) if k.endswith('95') else sum(values)
        total.append(out)
    save(dest/'waves.csv',rows)
    save(dest/'groups.csv',total)
    return total

def run(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    with tarfile.open(root/"http-h100.tgz") as t:
        for q in t:
            if not q.name.endswith('/Dynamic-C128.json'):
                continue
            r=json.load(t.extractfile(q))
            job=q.name.split('/')[1]
            edges=analyze(job,'formal',r['stage'],r['raw'])
            x=reduce_one(job[0],job,"formal",r['stage'],edges)
            assert x["itl95"]==r["http"]["itl_p95_ms"] and x["count"]==r["http"]["itl_intervals"]
            rows.append(x)
    assert len(rows)==24
    with tarfile.open(root/"cohort.tgz") as t:
        for arm in "ABCX":
            for trial in read(t,f'out/{arm}/completed.json'):
                if trial['warm']:
                    continue
                tag,mode=trial['tag'],trial['mode']
                r=read(t,f'out/{arm}/{tag}.json')
                seq=read(t,f'out/{arm}/queued/{tag}-0.json')
                edges=analyze(arm,mode,tag,r["raw"])
                x=reduce_one(arm,arm,mode,tag,edges,coda(seq,r["raw"]))
                assert x["itl95"]==trial["stats"]["itl_p95_ms"] and x["count"]==trial["stats"]["itl_intervals"]
                rows.append(x)
    assert len(rows)==72
    vals=combine(dest,rows)
    for mode in ('formal','small','index','large','free'):
        scope=[r for r in vals if r["mode"]==mode]
        row={k:sum(r[k] for r in scope)for k in scope[0] if k.endswith(('tail','_n')) or k=="count"}
        print(mode,"tail intervals",row["tail"],"early1/2:4/later",*[row[n+"_tail"] for n in ("first","gaps2_4","gaps5_plus")],
              "before last TTFT",row["began_before_last_first_tail"],"P present",row.get("has_p_in_step_range_tail"))
        for r in scope:
            if r["job"][0] in "BC":
                print(r["job"],'p95',*[round(r[k],2) for k in ("itl95","first_p95","gaps2_4_p95","gaps5_plus_p95","began_after_last_first_p95")],
                      "w/o P",round(r.get("without_p_p95",-1),2))

if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

