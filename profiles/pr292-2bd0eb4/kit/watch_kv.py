"""Read native gauge pages from a separate process. No HTTP scraping while timing."""
import sys, time, json, struct, mmap, os
from pathlib import Path
from prometheus_client.mmap_dict import MmapedDict
from measure292 import put
keys=('vllm:kv_cache_usage_perc','vllm:num_requests_running','vllm:num_requests_waiting')
def bind(folder):
    regs=[]
    for p in sorted(folder.glob('gauge_*.db')):
        fields=[]
        for row in MmapedDict.read_all_values_from_file(str(p)):
            name=json.loads(row[0])[1]
            if name in keys:fields.append((name,row[-1]))
        if fields:
            with p.open('rb') as f:regs.append((p.name,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ),fields))
    return regs
def main(d,cpu):
    os.sched_setaffinity(0,{cpu})
    regs=bind(d/'prom')
    meta={n:a for n,_,a in regs}
    if set(k for _,_,v in regs for k,_ in v)!=set(keys):
        put(d/'observer-ready.json',dict(bound=False,files=meta))
        return
    put(d/'observer-ready.json',dict(bound=True,files=meta,cpu=cpu,keys=list(keys)))
    start=t0=time.monotonic_ns()
    old=None;count=0;mx=0
    with (d/'gauges.jsonl').open('x') as f:
        while True:
            stamps={k:0.0 for k in keys}
            for _,m,fields in regs:
                for key,pos in fields:stamps[key]+=struct.unpack_from('d',m,pos)[0]
            t=time.monotonic_ns();count+=1;mx=max(mx,t-t0);t0=t
            cur=list(stamps.values())
            if cur!=old:
                print(json.dumps([t,*cur]),file=f)
                old=cur
            if count%50==0:
                f.flush()
                if (d/'observer-stop').exists() or t-start>1200*10**9:break
            time.sleep(.00025)
    put(d/'observer-end.json',dict(count=count,largest_poll_gap_ms=mx/1e6,duration_s=(t-start)/1e9,final=old))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
