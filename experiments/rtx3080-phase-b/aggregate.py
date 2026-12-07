"""Build the Phase B cost database from individual traces and unprofiled HTTP waves."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import csv
import json
import math
import re

HERE=Path('.')
COMMIT=(HERE/'commit.txt').read_text().strip()
def read(path):return json.loads(path.read_text())
def lines(path):return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
def pctl(xs,p):
    if not xs:return None
    return sorted(xs)[math.ceil(p*len(xs))-1]
def perf(reqs):
    arr=[[t for t,n in r['arrives'] for _ in range(n)] for r in reqs]
    n=sum(map(len,arr));duration=max(a[-1] for a in arr)-min(r['t0'] for r in reqs)
    ts=[(a[0]-r['t0'])*1000 for r,a in zip(reqs,arr)]
    it=[(y-x)*1000 for a in arr for x,y in zip(a,a[1:])]
    pot=[(a[-1]-a[0])*1000/(len(a)-1) for a in arr if len(a)>1]
    out=dict(output_tokens=n,requests=len(reqs),duration_s=duration,tok_s=n/duration,req_s=len(reqs)/duration)
    for k,v in [('ttft',ts),('itl',it),('tpot',pot),('e2e',[(a[-1]-r['t0'])*1000 for r,a in zip(reqs,arr)])]:
        for p in (.5,.95):out[f'{k}_p{int(p*100)}_ms']=pctl(v,p)
    return out

def observed_resources(d):
    path=d/'engine.log'
    txt=path.read_text(errors='replace') if path.exists() else ''
    def one(pattern,cast=float):
        m=re.search(pattern,txt);return cast(m[1].replace(',','')) if m else None
    native='native' in d.name
    info=lines(d/'info.jsonl')
    ctimes=[read(f) for f in sorted(d.glob('capture-time-r*.json'))]
    full=None
    if info:
        if native and isinstance(info[0],dict):
            ranks=info[0].get('results',[])
            if ranks and len(ranks[0])>2:full=ranks[0][2].get('FULL')
    start=ready=None
    if (d/'start').exists():start=int((d/'start').read_text())
    if (d/'ready').exists():ready=int((d/'ready').read_text())
    saved=one(r'startup warmup complete: (\d+) per-op graphs',int)
    metrics=(d/'cache-metrics.txt').read_text() if (d/'cache-metrics.txt').exists() else ''
    blocks=re.search(r'num_gpu_blocks="(\d+)"',metrics)
    measured=one(r'(\d[\d,]*) KV cache blocks \(',int)
    return dict(commit=COMMIT,arm=d.name,kv_blocks=int(blocks[1]) if blocks else measured,start=start,ready=ready,cold_start_s=ready-start if ready and start else None,graph_count=saved,full_native_count=full,graph_gib_per_rank=one(r'([\d.]+) GiB for CUDAGraph memory'),kv_tokens=one(r'GPU KV cache size: ([\d,]+) tokens',int),kv_gib=one(r'Current kv cache memory in use is ([\d.]+) GiB'),capture_s_per_rank=ctimes,capture_s_native_log=one(r'Graph capturing finished in ([\d.]+) secs') if native else None,returned_info=info)
clock_file=Path('clock-map.json')
clock_offset=read(clock_file)['unix_minus_perf_counter'] if clock_file.exists() else None
pair_file=Path('pair-overlap.csv')
pair_records=list(csv.DictReader(pair_file.open())) if pair_file.exists() else []
def parallel_window(reqs):
    if clock_offset is None or not pair_records:return dict(clock_samples=0,both_pairs_active_samples=0)
    lo=min(x['t0'] for x in reqs)+clock_offset;hi=max(x['arrives'][-1][0] for x in reqs)+clock_offset
    sampled=[x for x in pair_records if lo-1.5 <= float(x['unix_s']) <= hi+1.5]
    return dict(clock_samples=len(sampled),both_pairs_active_samples=sum('pair01-' in x['active_containers'] and ',' in x['active_containers'] for x in sampled))
def generation_summary(d):
    sample=defaultdict(dict)
    for v in lines(d/'sample.jsonl'):sample[v['live'],v['seed']][v['rep']]=v['ids'][:v['live']]
    out={}
    for ref in ('repeat','physical'):
        v=[(xs['shrink'],xs[ref]) for xs in sample.values() if 'shrink'in xs and ref in xs]
        pairs=[(a,b) for ls,rs in v for a,b in zip(ls,rs)]
        out[ref]=dict(equal_seq=sum(a==b for a,b in pairs),seqs=len(pairs),equal_tokens=sum(x==y for a,b in pairs for x,y in zip(a,b)),tokens=sum(len(a) for a,b in pairs))
    out['seed_changes']=sum(sample.get((w,1747),{}).get('shrink')!=sample.get((w,83),{}).get('shrink') for w in (3,5,7) if (w,1747) in sample and (w,83) in sample)
    for file,ref,actual in [('cancel','before','after'),('replacement','reference','survivors')]:
        for r in lines(d/(file+'.jsonl')):
            out[file]=dict(equal=sum(a==b for a,b in zip(r[ref],r[actual])),total=len(r[ref]),metrics=r.get('drained',r.get('metrics')),new_completed=len(r.get('replacements',[])))
    pre=lines(d/'preempt.jsonl')
    out['forced_preemption']=[dict(mode=v.get('mode','C'),temp=v['temp'],first_different=[next((i for i,(u,z) in enumerate(zip(a,b)) if u!=z),None) for a,b in zip(v['reference'],v['resumed'])],victims=[x for x in pre if re.search(r'(?:^|-)preempttest'+v.get('mode','')+str(int(v['temp']*100))+r's\d+(?:-|$)',x[0])],seqs=len(v['reference']),equal=sum(a==b for a,b in zip(v['reference'],v['resumed'])),frozen=v['frozen']) for v in lines(d/'preempt_test.jsonl')]
    ms=lines(d/'pressure_metrics.jsonl');results=lines(d/'pressure_outputs.jsonl')+lines(d/'pressure_extra_outputs.jsonl')
    if ms:
        out['soak']=dict(samples=len(ms),peak_kv=max(v['kv'] for v in ms),kv_p50=median(v['kv'] for v in ms),above90=sum(v['kv']>=.9 for v in ms),samples_waiting=sum(v['waiting']>0 for v in ms),actual_preemptions=sum(bool(re.search(r'(?:^|-)pressure(?:extra)?s\d+(?:-|$)',x[0])) for x in pre),requests=len(results),tokens=sum(len(v['ids']) for v in results),completed=lines(d/'pressure_end.jsonl'),sample_duration_s=max(v['at'] for v in ms)-min(v['at'] for v in ms))
    witnesses={};geometries={}
    for typ in ('shrink','physical'):
        seen=defaultdict(list);bad=[];active=[]
        for ff in sorted(d.glob('rng-'+typ+'-r*.json')):
            rows=read(ff)
            if rows:active.append(ff.name)
            for row in rows:
                valid=(row['live']==len(row['ids'])==row['logit_rows']==len(row['seeds'])==len(row['positions'])==len(set(row['slots'])))
                if not valid:bad.append(row)
                for req,seed,pos in zip(row['ids'],row['seeds'],row['positions']):
                    m=re.search(r'rng(?:shrink|physical)s(\d+)',req)
                    if m and int(m[1])<3:seen[(ff.stem.split('-r')[-1],int(m[1]))].append([seed,pos])
        witnesses[typ]=seen
        geometries[typ]=dict(active_files=active,bad=bad)
    if witnesses['shrink'] or witnesses['physical']:
        keys=set(witnesses['shrink'])|set(witnesses['physical'])
        out['rng_state']=dict(row_histories=len(keys),equal=sum(witnesses['shrink'].get(k)==witnesses['physical'].get(k) for k in keys),expected=sum(witnesses['shrink'].get(k)==[[451+k[1],i] for i in range(31,43)] for k in keys),geometry=geometries)
    cancels={v['label']:v for v in lines(d/'matched_cancel.jsonl')}
    if cancels:
        out['matched_cancel']={}
        for name in ('free','fixed'):
            l=cancels.get(name+'natural');r=cancels.get(name+'abort')
            if not l or not r:continue
            def norm(v):return [(e['op'],e['depth'],e['live'],e['physical'],e['path'],tuple(e['pos']),tuple(re.search(r's(\d+)(?:-|$)',q)[1] for q in e['req'])) for e in v]
            aa=d/('cancelmatch-'+name+'natural-r0.json');bb=d/('cancelmatch-'+name+'abort-r0.json')
            out['matched_cancel'][name]=dict(gate_before=[l['gate'],r['gate']],same_geometry=norm(read(aa))==norm(read(bb)) if aa.exists() and bb.exists() else None,survivors_equal=sum(a==b for a,b in zip(l['survivors'],r['survivors'])),survivors=len(l['survivors']),new_equal=l['replacement']==r['replacement'])
    owners=d/'reuse-r0.json' 
    if owners.exists():
        data=read(owners);pages=defaultdict(set);slots=defaultdict(set);buffers=set()
        for req,pos,slot,addr,block,ptr in data:
            slots[slot].add(req);buffers.add(ptr)
            if addr>=0:pages[addr//block].add(req)
        out['pressure_reuse']=dict(requests=len(data),observed_slots=len(slots),reassigned_slots=sum(len(v)>1 for v in slots.values()),observed_pages=len(pages),reassigned_pages=sum(len(v)>1 for v in pages.values()),max_page_owners=max(map(len,pages.values()),default=0),static_positions_buffers=len(buffers))
    return out

def signature(v):return(v['op'],v['depth'],v['live'],v['physical'],v['path'],v['prefill'],tuple(v['req']),tuple(v['pos']))
def reuse(rows):
    slots=defaultdict(set);addresses=defaultdict(set);bad=[]
    for r in rows:
        if 'slots' not in r:continue
        if len(set(r['slots']))!=r['live'] or r['logit_rows']!=r['live'] or any(x!=-1 for x in r['tail']):bad.append(signature(r)[:5])
        for slot,addr,q in zip(r['slots'],r['kv0'],r['req']):
            slots[slot].add(q)
            if addr>=0:addresses[addr].add(q)
    return dict(slots=len(slots),slots_reassigned=sum(len(v)>1 for v in slots.values()),max_slot_owners=max(map(len,slots.values()),default=0),kv_token_addresses=len(addresses),kv_addresses_reassigned=sum(len(v)>1 for v in addresses.values()),bad=bad)

native_kernels=[];capture=[];cost=[];trace_hist=[];ranks=[];timed=[];resources=[];correct={};failures={}
for d in sorted([*HERE.glob('t[24]*'),*HERE.glob('pair01-t2*')]):
    if not d.is_dir():continue
    tp=2 if d.name.startswith('pair01') else int(d.name[1]);resources.append(observed_resources(d));correct[d.name]=generation_summary(d)
    for f in sorted(d.glob('native-kernels-w*-r*.json')):
        match=re.search(r'w(\d+)-r(\d+)',f.name)
        kern=[e for e in read(f).get('traceEvents',[]) if e.get('cat','').lower()=='kernel' and 'dur' in e]
        comm=[e for e in kern if re.search(r'nccl|allreduce|all_reduce|allgather|all_gather|cross_device_reduce',e['name'],re.I)]
        native_kernels.append(dict(arm=d.name,tp=tp,nominal_width=int(match[1]),rank=int(match[2]),total_kernels=len(kern),collective_kernels=len(comm),summed_collective_ms=sum(e['dur'] for e in comm)/1000,kernel_names=dict(Counter(e['name'] for e in comm))))
    for f in sorted(d.glob('capture-bytes-r*.json')):
        rank=int(f.stem.split('-r')[-1]);ops=defaultdict(list)
        for mode,width,op,depth,method,shape,size in read(f):
            ops[mode,width,op,depth].append((method,size))
        for (mode,width,op,depth),calls in ops.items():
            capture.append(dict(arm=d.name,tp=tp,rank=rank,graph_mode=mode,width=width,op=op,depth=depth,collective_count=len(calls),collective_input_bytes=sum(n for _,n in calls),methods=dict(Counter(x for x,_ in calls))))
    failures[d.name]=lines(d/'failures.jsonl')
    for v in lines(d/'waves.jsonl'):
        timed.append(dict(arm=d.name,tp=tp,mode=v['mode'],suite='fixed-pair01' if d.name.startswith('pair01') else v['suite'],case=v['case'],concurrency=v['c'],round=v['i'],**parallel_window(v['requests']),**perf(v['requests'])))
    for f in sorted(d.glob('*-r0.json')):
        label=f.stem[:-3]
        if label.startswith(('capture-','pad','native-')):continue
        if label.startswith('native-kernels'):continue
        a=read(f)
        if not isinstance(a,list) or not a or not isinstance(a[0],dict) or 'op' not in a[0]:continue
        copies=[d/(label+f'-r{r}.json') for r in range(tp)]
        sig=[signature(x) for x in a]
        same=all(g.exists() and [signature(x) for x in read(g)]==sig for g in copies)
        ranks.append(dict(arm=d.name,label=label,stages=len(sig),ranks=tp,identical=same))
        if label=='slots':correct[d.name]['slot_evidence']=reuse(a)
        hist=Counter((r['op'],r['depth'],r['live'],r['physical'],r['path']) for r in a if not r['prefill'])
        trace_hist.extend(dict(arm=d.name,label=label,op=op,depth=dep,live=n,physical=m,path=p,stages=v) for (op,dep,n,m,p),v in hist.items())
        if not label.startswith('cost-'):continue
        _,context,w,bucket,mode=label.split('-')
        for rank,file in enumerate(copies):
            if not file.exists():continue
            lookup=defaultdict(list);geom=d/f'capture-bytes-r{rank}.json'
            if geom.exists():
                for graph_mode,width,op,depth,method,shape,size in read(geom):
                    if graph_mode=='FULL':lookup[width,op,depth].append((method,size))
            for row in read(file):
                if row['prefill']:continue
                geo=lookup[row['physical'],row['op'],row['depth'] if row['op']=='core' else 0]
                ms=row.get('collective_ms');expected=int(w)
                entry=dict(arm=d.name,superseded=(d.name=='t2cost' and Path('t2cost-repeat/ready').exists()),rank=rank,tp=tp,mode=mode,op=row['op'],depth=row['depth'],prompt_context=int(context),position_min=min(row['pos']),position_max=max(row['pos']),target_live=expected,requested_bucket=int(bucket),at_target=(row['live']==expected and row['physical']==(int(bucket) or expected) and row['path']==('eager' if mode=='eager' else 'graph')),live=row['live'],physical=row['physical'],path=row['path'],pad_ratio=row['physical']/row['live']-1,step_ms=row['ms'],collective_ms=ms,other_stream_ms=row['ms']-ms if ms is not None else None,prepare_host_ms=row.get('prepare_host_ms'),attention_prepare_host_ms=row.get('attention_prepare_host_ms'),collective_count=row.get('collective_count'),collective_input_bytes=row.get('eager_bytes') if row['path']=='eager' else sum(x[1] for x in geo) if geo else None)
                cost.append(entry)
def output(name,rows):
    Path(name+'.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1,allow_nan=False))
    if not rows:return
    with Path(name+'.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
reference=[]
for d in sorted([*HERE.glob('reference-fixed-tp*'),*HERE.glob('pair01-reference-tp2')]):
    if not d.is_dir():continue
    for v in lines(d/'waves.jsonl'):
        reference.append(dict(commit='eb2cd19d4ea85963855a2e9c5f3aa6c120343242',candidate_suite='fixed-pair01' if d.name.startswith('pair01') else 'fixed-all',tp=int(d.name[-1]),mode=v['mode'],suite=v['suite'],case=v['case'],concurrency=v['c'],round=v['i'],**parallel_window(v['requests']),**perf(v['requests'])))
output('phase-a-reference-rounds',reference);output('native-communication',native_kernels)
output('capture-cost',capture);output('performance-rounds',timed);output('width-histogram',trace_hist);output('stage-cost',cost);output('rank-consistency',ranks)
Path('GRAPH-COST-DATABASE.json').write_text(json.dumps(dict(schema_version=1,commit=COMMIT,source='nemo-server, RTX 3080 20GB',units={'step_ms':'rank-local CUDA event elapsed time, diagnostic replay','other_stream_ms':'step elapsed minus measured collective intervals, includes launch gaps and staging','collective_input_bytes':'sum of all_reduce/all_gather input tensor sizes on this rank, not link traffic','prepare_host_ms':'host time spent inside prepare_inputs, includes enqueue work'},resources=resources,native_kernel_windows=native_kernels,capture_payloads=capture,serving_rounds=timed,width_histogram=trace_hist,stage_measurements=cost,rank_checks=ranks),separators=(',',':'),allow_nan=False))
Path('correctness-index.json').write_text(json.dumps(correct,indent=1));Path('failures-index.json').write_text(json.dumps(failures,indent=1))
