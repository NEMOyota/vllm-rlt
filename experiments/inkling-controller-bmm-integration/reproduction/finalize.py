import csv,hashlib,json,statistics as st,sys
from pathlib import Path
from collections import Counter,defaultdict
p=Path(sys.argv[1])
def parse(f): return list(csv.DictReader((p/f).open()))
rows=parse('performance-windows.csv'); services=parse('service-resources.csv'); jit=parse('runtime-jit-events.csv')
d=defaultdict(dict)
for r in rows:
    k=(r['configuration'],r['case'],int(r['c']))
    d[k].setdefault(r['arm'],[]).append(r)
def med(rs,k): return st.median(float(r[k]) for r in rs)
kinds={'binding_vs_historical':'CH','total_vs_native':'C0'}
cost=[]
for (b,w,c),arms in sorted(d.items()):
    if not all(len(arms.get(a,[]))==3 for a in ('C0','C1','CH')):continue
    item=dict(budget=b,case=w,c=c)
    for k,a in kinds.items():
        for metric in ('tok_s','TTFT_p95_ms','TPOT_p95_ms','ITL_p95_ms','ITL_p99_ms'):
            if all(r[metric] for r in arms[a]+arms['C1']) and med(arms[a],metric)!=0:
                item[k+'_'+metric+'_pct']=100*(med(arms['C1'],metric)/med(arms[a],metric)-1)
    cost.append(item)
def write(f,rr):
    cols=list(dict.fromkeys(c for x in rr for c in x))
    with (p/f).open('w') as h:
        wr=csv.DictWriter(h,cols);wr.writeheader();wr.writerows(rr)
write('performance-comparisons.csv',cost)
res=p/'PERFORMANCE-REGRESSION.md'
lines=[res.read_text(),'','## Performance interpretation','']
if len(cost)==12:
    for b in ['fixed','memory']:
        xs=[x for x in cost if x['budget']==b]
        for k,a in kinds.items():
            col=k+'_tok_s_pct'; worst=min(xs,key=lambda x:x[col]);best=max(xs,key=lambda x:x[col])
            lines.append(f'- {b} budget, C1 vs {a}. Median of six workload-level throughput changes {st.median(x[col] for x in xs):+.2f}%. Range {worst[col]:+.2f}% ({worst["case"]} C{worst["c"]}) to {best[col]:+.2f}% ({best["case"]} C{best["c"]}). Each workload compares three-run medians.')
    tails=sorted((x for x in cost if 'binding_vs_historical_ITL_p95_ms_pct' in x),key=lambda x:x['binding_vs_historical_ITL_p95_ms_pct'],reverse=True)
    lines.append('')
    for x in tails[:3]:
        lines.append(f'- {x["budget"]} {x["case"]} C{x["c"]}: client-visible ITL P95 changed {x["binding_vs_historical_ITL_p95_ms_pct"]:+.2f}% relative to CH.')
lines+=['','## Resource observations','']
for budget in ('fixed','memory'):
    for arm in ('C0','CH','C1'):
        ss=[x for x in services if x['configuration']==budget and x['arm']==arm]
        if not ss:continue
        vals=[v for x in ss for v in json.loads(x['capture_samples']) if not v.get('profile_only')]
        rng=lambda a:(min(a),max(a)) if a else None
        lines.append(f'- {budget} {arm}, per-rank graph count {sorted(set(x["graph_count"] for x in ss))}, blocks {sorted(set(x["blocks"] for x in ss))}, effective KV tokens {sorted(set(x["kv_capacity_tokens"] for x in ss))}, capture bytes {rng([v["bytes"] for v in vals])}, capture seconds {rng([round(v["seconds"],2) for v in vals])}, total peak device MiB {rng([int(x["peak_device_MiB"]) for x in ss if x["peak_device_MiB"]])}.')
lines+=['','## Runtime JIT evidence','']
for a in ('C0','CH','C1'):
    selected=[x for x in jit if x['service'].split('-')[1]==a and x['kernel'].rstrip('.')=='bmm_kernel']
    lines.append(f'- {a}: {len(selected)} logged bmm_kernel runtime JIT warnings. Window classifications {dict(Counter(r["classification"] for r in selected))}.')
lines+=['','These are logged events from the native JIT monitor. The engine timestamps have one-second resolution. Events near a window boundary remain ambiguous. The monitor does not provide an isolated compile latency. The historical reference uses the archived kernel and blend body in the same source baseline via a reference subclass. Separate process starts, request scheduling and ordinary run-to-run variation remain in the measurements. These comparisons do not isolate Python method dispatch time.']
res.write_text('\n'.join(lines)+'\n')
