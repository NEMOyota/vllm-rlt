import csv, json, math, statistics as st, sys, re
from pathlib import Path
from collections import Counter
root, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
def write(name, rows):
    keys=list(dict.fromkeys(k for x in rows for k in x))
    with (dest/name).open("w") as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def read(p):return json.loads(p.read_text())
def pct(values,q):return sorted(values)[math.ceil(len(values)*q)-1] if values else None
def short(p):return str(p.relative_to(root))
services=[]; windows=[]; throughput={}
for p in sorted(root.glob('serving/*/windows.jsonl')):
    d=p.parent;budget,arm,rep=d.name.split('-')
    ranks=read(d/'effective.json')
    info=dict(id=d.name,configuration=budget,arm=arm,repetition=int(rep),blocks=ranks[0]['blocks'],startup_s=float((d/'healthy').read_text())-float((d/'start').read_text()))
    for rank,x in enumerate(ranks):
        s=dict(info,rank=rank)
        for k in ('capture_samples','model_bytes','activation_peak_bytes','full_decode_sizes','inventory','graph_count','per_op','extensible','enabled','tp','kv_dtype'):
            if k in x:s[k]=json.dumps(x[k])
        if (d/'gpu.csv').exists():
            gpu=[int(i.split(',')[2].strip().split()[0]) for i in (d/'gpu.csv').read_text().splitlines()[1:] if len(i.split(','))==4 and i.split(',')[1].strip()==str(2+rank) and i.split(',')[2].strip().split()[0].isdigit()]
            s['peak_device_MiB']=max(gpu,default=None)
        if (d/f'route-r{rank}.json').exists():
            events=read(d/f'route-r{rank}.json')
            s['diagnostic_route_counts']=json.dumps(Counter(str(e.get("path")) for e in events))
        log=d/"engine.log"
        if log.exists():
            message=log.read_text(errors="replace")
            s["kv_capacity_tokens"]=next(iter(re.findall(r"GPU KV cache size: ([0-9,]+) tokens",message)),None)
            s["warmup_messages"]=json.dumps(re.findall(r"JIT kernel warmup finished in [0-9.]+s",message))
        services.append(s)
    for line in p.read_text().splitlines():
        w=json.loads(line);rs=w['requests']
        if w['rep']<0:continue
        ttft=[];tpot=[];itl=[];singles=0;n=0
        for x in rs:
            a=x['arrives'];n+=len(x['ids']);ttft.append(1000*(a[0][0]-x['t0']))
            if len(x['ids'])>1:tpot.append(1000*(a[-1][0]-a[0][0])/(len(x['ids'])-1))
            if all(v==1 for _,v in a):
                singles+=1
                itl.extend(1000*(b[0]-a0[0]) for a0,b in zip(a,a[1:]))
        tok=n/(max(x['arrives'][-1][0] for x in rs)-min(x['t0'] for x in rs))
        row=dict(info,case=w['case'],c=w['c'],outputs=n,requests=len(rs),tok_s=tok,itl_valid_requests=singles,itl_samples=len(itl))
        for label,measure in [('TTFT',ttft),('TPOT',tpot),('ITL',itl)]:
            row.update({label+'_'+q+'_ms': val for q,val in [('mean',st.mean(measure) if measure else None),('p50',pct(measure,.50)),('p95',pct(measure,.95)),('p99',pct(measure,.99))]})
        windows.append(row);throughput.setdefault((budget,w['case'],w['c'],arm),[]).append(tok)
write('performance-windows.csv',windows);write('service-resources.csv',services)
lines=['# Performance regression','',f'{len(windows)} formal windows recovered. Arm C0 uses native BMM. CH invokes the archived blend through an instance-specific reference subclass. C1 uses the production binder. All three use sparse capture and padding. Each service warms each workload before timed calls. Dedicated route diagnostics follow timed calls.','', '|Budget|Workload|C|C0 tok/s|CH tok/s|C1 tok/s|C1 vs C0|C1 vs CH|','|---|---|---:|---:|---:|---:|---:|---:|']
for b,w,c in sorted({k[:3] for k in throughput}):
    arms=[throughput.get((b,w,c,a),[]) for a in ('C0','CH','C1')]
    if all(len(a)==3 for a in arms):
        v=list(map(st.median,arms))
        lines.append(f'|{b}|{w}|{c}|{v[0]:.2f}|{v[1]:.2f}|{v[2]:.2f}|{100*(v[2]/v[0]-1):+.2f}%|{100*(v[2]/v[1]-1):+.2f}%|')
lines+=['','Throughput is total actual output tokens divided by the client window duration. ITL includes only requests with one token per observed event. Raw windows contain timestamps and generated token IDs. The table requires three rounds per arm. Empty cells or missing configurations have no qualified performance comparison.']
(dest/'PERFORMANCE-REGRESSION.md').write_text('\n'.join(lines)+'\n')
rows=[]
for p in sorted(root.glob('**/runs/*/*/client-status.json')):
    d=p.parent;args=read(d/'argv.json'); ranks=d/'data/ranks.json'
    rows.append(dict(path=short(d),client_exit=read(p).get("client_exit", "failed"),src=next((s.split(':')[0].split('/')[-1] for s in args if s.endswith(':/src:ro')),None),config=args[args.index('--additional-config')+1] if '--additional-config' in args else None,bindings=[sorted(set(x.get('binding',[]))) for x in read(ranks)] if ranks.exists() else []))
(dest/'model-runs.json').write_text(json.dumps(rows,indent=2)+'\n')
