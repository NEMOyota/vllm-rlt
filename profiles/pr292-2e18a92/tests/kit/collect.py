"""Offline extraction. Keep every window, alert for incomplete runs, don't pool devices."""
from pathlib import Path
import json,math,csv,sys,re,statistics as st,collections,hashlib
def read(p,default=None):
    if p.is_file():return json.loads(p.read_bytes())
    return default
def save(f,rows):
    with f.open('w') as h:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(h,keys,extrasaction='raise');w.writeheader();w.writerows(rows)
def quant(xs,q):
    if not xs:return None
    v=sorted(xs);j=q*(len(xs)-1)
    return v[int(j)]+(v[math.ceil(j)]-v[int(j)])*(j-int(j))
def extra(raw,work):
    m=re.fullmatch('m([0-9]+)-([0-9]+)',work)
    if not m:return {}
    leader_count=int(m[1]);width=leader_count+1
    followers=[r for r in raw if r['index']%width==leader_count and not r.get('error')]
    leads=[r for r in raw if r['index']%width!=leader_count and not r.get('error')]
    ttft=[(r['events'][0][0]-r['start'])/1e6 for r in followers]
    gaps=[(b[0]-a[0])/1e6 for r in leads if all(e[1]==1 for e in r['events']) for a,b in zip(r['events'],r['events'][1:])]
    return dict(follower_count=len(ttft),follower_ttft_p50_ms=quant(ttft,.5),follower_ttft_p95_ms=quant(ttft,.95),leader_max_gap_ms=max(gaps,default=None),leader_itl_p95_ms=quant(gaps,.95))
def collect(root,dd,names=()):
    dd.mkdir(exist_ok=True,parents=True)
    windows=[];sessions=[];routes=[];ids={}
    for d in sorted((root/'out').iterdir()):
        if names and d.name not in names:continue
        obj=read(d/'contract.json',{})
        if not obj or obj['test']=='dry':continue
        g=lambda k:read(d/f'{k}.json',{})
        job=obj['name']; arm=obj['arm'];mode=obj['test']
        info=g('startup')
        head=dict(job=job,arm=arm,arch=obj['arch'],grid=obj['grid'],test=mode,
            sha=obj['commit']['commit'],lane=job.split('-')[0])
        svc=g('service')
        finished=g('finished')
        rates=g('last-drain')
        stat=dict(**head,ready_s=svc.get('ready_s'),auto=svc.get('marker'),finished=bool(finished),issues=finished.get('issues'),
                  rc=g('shutdown').get('rc'),remaining=g('shutdown').get('remaining'),device_pair=g('environment').get('gpus','').replace('\n','; '),
                  nblocks=info[0]['cache_blocks'] if info else None,graphs=info[0]['graphs'] if info else None,
                  num_expected=len(obj['work'])*obj['nruns'] if mode=='formal' else 0,
                  num_measured=0,drain=all(rates.get('vllm:'+k)==0 for k in ('num_requests_waiting','num_requests_running','kv_cache_usage_perc')) if rates else None,
                  nan= rates.get('vllm:corrupted_requests_total'),preempt= rates.get('vllm:num_preemptions_total'))
        for i,r in enumerate(g('end') or []):
            stat.update({f'{k}_{i}':v for k,v in r['mem'].items()})
            for k in ('loop_states','draft_states','active_rows'):
                stat[f'{k}_{i}']=r.get(k)
        gauges=[]
        if (d/'gauges.jsonl').exists() and g('observer-end'):
            gauges=[json.loads(x) for x in (d/'gauges.jsonl').read_text().splitlines()]
            stat['kv_high_water_sample']=round(max((r[1] for r in gauges),default=0)*stat['nblocks'])
        for f in sorted(d.glob('hits-*.json')):
            for r in read(f):
                raw=read(d/f'routes-{f.stem[5:]}-{r["rank"]}.json')
                kinds=collections.Counter()
                for x in raw:
                    if x['op']=='core' and x['reuse'] and not all(g[2] for g in x['graphs']):stat['nonreplayed']=True
                    if x['op']=='core':
                        kinds[x['kind']+'-steps']+=1
                        kinds[x['kind']+'-rows']+=x['rows']
                        if x['reuse']:
                            kinds[x['kind']+'-binds']+=1
                            kinds[x['kind']+'-reused-rows']+=x['rows']
                            if x['ordered'] is False:kinds['reordered']+=1
                        if x['kind']=='decode' and x['rows']>4:
                            for g in x['graphs']:
                                if g[2]:kinds['above4-'+g[0]+str(g[1])]+=1
                        if x['kind']=='mixed' and x['t']>512:kinds['wide-mixed']+=1
                routes.append(dict(**head,work=f.stem[5:],**r,**kinds))
        for f in sorted(d.glob('*/*.json')):
            if f.parent.name!='diag' and not f.parent.name.startswith('formal-'):continue
            if f.stem.endswith('-drain'):continue
            a=read(f); stamp=a['stage']
            if stamp!='diag':stat['num_measured']+=1
            dr=read(f.with_name(f.stem+'-drain.json'),{})
            rec=dict(**head,work=a['name'],stage=stamp,hash=a['work_sha'],jit=len(dr['jit']) if dr else None,**a['http'])
            rec.update(extra(a['raw'],a['name']))
            if gauges:
                lo=min(x['start'] for x in a['raw']);hi=max(x['end'] for x in a['raw'])
                rec['sampled_peak_kv']=round(max((r[1] for r in gauges if lo<=r[0]<=hi),default=0)*stat['nblocks'])
            windows.append(rec)
            ids.setdefault(job,{})[a['name']+'@'+stamp]=dict(hash=a['work_sha'],ids=[r.get('ids') if not r.get('error') else None for r in a['raw']])
        sessions.append(stat)
    save(dd/'windows.csv',windows);save(dd/'sessions.csv',sessions);save(dd/'routes.csv',routes)
    (dd/'ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n')
    return windows,sessions,routes
if __name__=='__main__':
    w,s,r=collect(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
    print(len(w),'windows (incl diagnostics)',len(s),'sessions',sum(bool(a['finished']) for a in s),'finished',len(r),'route counters')
    for a in s:
        if not a['finished'] or a['issues']:print('check',a['job'],str(a.get('issues'))[:120])

