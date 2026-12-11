import csv,json,statistics as st,sys
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1])
rows=list(csv.DictReader((p/'performance-windows.csv').open()))
obs={(r['configuration'],r['arm'],int(r['repetition']),r['case'],int(r['c'])) for r in rows}
assert len(obs)==len(rows)
grid=[]
for b in ['fixed','memory']:
    for a in ['C0','CH','C1']:
        for rep in range(3):
            for w,c in [('fixed',1),('mixed',8),('azure',32),('azure',64),('dynamic',64),('dynamic',128)]:
                key=b,a,rep,w,c
                status='MEASURED' if key in obs else 'NOT RUN'
                grid.append((*key,status,'qualification' if b=='fixed' else 'retained partial data'))
with (p/'window-status.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['budget','arm','rep','workload','concurrency','status','scope']);writer.writerows(grid)
counts={b:Counter(x[5] for x in grid if x[0]==b) for b in ('fixed','memory')}
print(counts)
assert counts['fixed']=={'MEASURED':54} and counts['memory']=={'MEASURED':18,'NOT RUN':36}
res=p/'PERFORMANCE-REGRESSION.md';s=res.read_text();marker='## Performance interpretation'
a,b=s.split(marker)
# Prepend scope and clarify comparisons. Network-memory budget had a single round.
s=a.replace('# Performance regression','# Fixed-KV performance qualification',1).replace('72 formal windows recovered.','54 fixed-KV formal windows qualified for comparison. The 18 completed 90% memory-budget windows are archived separately in scope; 36 further windows are NOT RUN. The memory-budget series has no three-round comparison.')+marker+b
cost=list(csv.DictReader((p/'performance-comparisons.csv').open()))
s+='\n## Instance binding versus historical blend at fixed KV\n\n'
s+='|Workload|Throughput|TTFT P95|TPOT P95|ITL P95|ITL P99|\n|---|---:|---:|---:|---:|---:|\n'
for x in cost:
    cols=['tok_s','TTFT_p95_ms','TPOT_p95_ms','ITL_p95_ms','ITL_p99_ms']
    vals=[x.get('binding_vs_historical_'+m+'_pct') for m in cols]
    s+='|'+x['case']+' C'+x['c']+'|'+ '|'.join(f'{float(v):+.2f}%' if v else 'unavailable' for v in vals)+'|\n'
ratio=[float(x['binding_vs_historical_tok_s_pct']) for x in cost]
s+=f'\nThe workload median throughput change is {st.median(ratio):+.2f}%, with {min(ratio):+.2f}% to {max(ratio):+.2f}% across cells. Each cell uses three unprofiled rounds per implementation. No equivalence margin or statistical power target was prespecified. Interpret the estimates and the per-window spread directly. Raw latency values and ITL coverage are in performance-windows.csv.\n'
res.write_text(s)
for budget in ('fixed','memory'):
    selected=[r for r in rows if r['configuration']==budget]
    name='fixed-kv-windows.csv' if budget=='fixed' else 'memory90-partial-windows.csv'
    with (p/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(selected)
