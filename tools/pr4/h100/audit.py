"""Read-only evidence reconstruction, independent of service and benchmark exit codes."""
import csv,json,hashlib,sys,math,statistics,time,re
from collections import Counter,defaultdict
from pathlib import Path
import series as s
import community
from series import read
def emit(p,rows):
    fields=list(dict.fromkeys(k for x in rows for k in x))
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def safe(v,p):
    return s.m.quant(v,p) if v else None
def compact_bench(d,key,rep,c):
    ff=s.INPUTS[key]
    data=read(d/'bench.json');ev=read(d/'evidence.json')
    assert ev['file_sha']==hashlib.sha256((d/'bench.json').read_bytes()).hexdigest()
    assert ev['input_sha']==ff['sha256'] and ev['arm']==c['arm'] and ev['rep']==rep and key==ev['workload']
    assert read(d/'sample.json')['text_sha']==ff['text_sha']
    n=ff['count']
    argv=read(d/'argv.json')
    expected=community.arguments(key,argv[argv.index('--base-url')+1],c['model'],c['arm'],rep,argv[argv.index('--result-dir')+1])
    assert argv[3:]==expected
    assert data['num_prompts']==n==data['failed']+data['completed'] and data['max_concurrency']==ff['concurrency']
    assert len(data['output_lens'])==len(data['generated_texts'])==len(data['input_lens'])==n
    assert data['failed']==ev['failed'] and data['total_output_tokens']==sum(data['output_lens'])
    invalid=[i for i,(nt,ni) in enumerate(zip(data['output_lens'],data['input_lens']))
        if not (0<nt<=ff['out_cap'] and (not ff['ignore_eos'] or nt==ff['out_cap']) and ni==ff['input_lens'][i])]
    assert invalid==ev['invalid']
    row=dict(phase=c['phase'],arm=c['arm'],workload=key,rep=rep,revision=c['revision'],
        input_sha=ev['input_sha'],requests=n,failed=data['failed'],invalid_lengths=len(invalid),
        output_tokens=data['total_output_tokens'],wall_s=data['duration'],output_tps=data['output_throughput'],
        completed_rps=data['request_throughput'],itl_intervals=sum(map(len,data['itls'])),
        itl_count_mismatch=sum(len(x)!=max(0,n-1) for x,n in zip(data['itls'],data['output_lens'])))
    for metric,label in [('tpot','tpot'),('ttft','ttft'),('e2el','e2e'),('itl','itl')]:
        for q in (50,95,99):
            row[f'{label}_p{q}_ms']=data[f'p{q}_{metric}_ms']
    if not invalid and not data['failed']:
        values=dict(ttft=data['ttfts'],e2e=data['latencies'],
            tpot=[(x-y)/(k-1) for x,y,k in zip(data['latencies'],data['ttfts'],data['output_lens']) if k>1])
        for k,vals in values.items():
            for q in (50,95,99):
                assert abs(safe([1000*v for v in vals],q/100)-row[f'{k}_p{q}_ms'])<1e-4,(key,rep,k,q)
        assert math.isclose(row['output_tokens']/row['wall_s'],row['output_tps'],rel_tol=1e-6)
    seq=[(hashlib.sha256(text.encode()).hexdigest(),length) for text,length in zip(data['generated_texts'],data['output_lens'])]
    return row,seq
def dispatch(d,c):
    events=[json.loads(line) for line in (d/'scheduler.jsonl').read_text().splitlines()]
    stats=[];reqs=[]
    for i,name in enumerate(c['names']):
        tag=f'audit{i}'
        w=read(d/f'{tag}.json')
        assert name==w['name']
        assert not any('error' in x for x in w['raw'])
        pairs=[read(d/f'physical-{tag}-r{r}.json') for r in range(2)]
        assert pairs[0] and pairs[0]==pairs[1]
        assert {v['count'] for v in w['physical']}=={len(pairs[0])}
        ep=[e for e in events if w['begin']<=e['ts']<=w['end']]
        ds=[x for x in ep if x['event']=='dispatch']
        releases=[x for x in ep if x['event']=='release']
        adds=[x for x in ep if x['event']=='add']
        assert len(adds)==len(w['raw'])==len(releases)
        assert all(not x['placeholders'] and not x['inflight'] and not any(x['remaining']) for x in releases)
        assert not any(e['bad_core'] for e in ds)
        assert all(e['d_enabled']==(c['arm']!='F') and e['rf']==(c['arm'] in ('G2','G3')) for e in ds)
        assert all(e['configured']==s.SCHEDULE.get(c['arm']) for e in ds)
        new=[]
        for a in adds:
            rid=a['req']; hits=[t for t in ds if rid in t['admitted']]
            assert hits, (rid,tag)
            start=hits[0]
            waits=[t for t in ds if rid in t['waiting'] and t['ts']<start['ts']]
            valid=[t for t in waits if t['rows']]
            reasons=Counter(t['waiting'][rid][1] for t in valid)
            raw,=[x for x in w['raw'] if x['request_id'] in rid]
            done,=[e for e in releases if e['req']==rid]
            assert done['emitted']==len(raw['ids'])==a['budget']
            new.append(dict(phase=c['phase'],arm=c['arm'],workload=name,request=raw['request_id'],
                prompt=a['prompt'],budget=a['budget'],cohort='short' if a['prompt']<=256 else 'long',
                wait_ms=(start['ts']-a['ts'])/1e6,wait_schedules=len(waits),wait_dispatches=len(valid),
                eligible=reasons['eligible_snapshot'],kv=reasons['kv_at_entry'],slots=reasons['slots'],
                window=reasons['prefill_window'],throttle=reasons['throttle'],other=reasons['not_ready'],
                resumes=len(hits)-1,first_dispatch=start['num'],released=True))
        reqs.extend(new)
        sub=[e for e in ds if e['rows']]
        physical=pairs[0]
        core=[x for x in physical if x[0]=='core']
        dec=[x for x in core if x[4] and x[4]==x[1]]
        assert core and dec
        if name=='active':
            longs=[e['ts'] for e in adds if e['prompt']>256]
            shorts=[e['req'] for e in adds if e['prompt']<=256]
            active=sum(any(x['event']=='schedule' and x['ts']<min(longs) and any(span[0]==r and not span[4] for span in x['spans']) for x in ep)
                       and any(x['event']=='release' and x['ts']>min(longs) and x['req']==r for x in ep) for r in shorts)
        else:active=None
        rec=dict(phase=c['phase'],arm=c['arm'],workload=name,blocks=c['capacity'],requests=len(new),
            prelude=sum(t['op']=='prelude' for t in sub),core=sum(t['op']=='core' for t in sub),
            coda=sum(t['op']=='coda' for t in sub),empty=len(ds)-len(sub),dispatches=len(sub),
            physical_per_rank=len(physical),direct_core=sum(v[-1] for v in physical),
            core_tokens_per_forward=statistics.mean(x[2] for x in core),
            core_rows_per_forward=statistics.mean(x[1] for x in core),
            decode_core_width=statistics.mean(x[1] for x in dec),
            decode_physical_width=statistics.mean(x[3] for x in dec),
            early=sum(len(t['d_hits']) for t in sub),rf_contested=sum(t['rf_contested'] for t in sub),
            rf_reordered=sum(t['reordered'] for t in sub),shared=sum(e['event']=='sharing' and e['chosen'] for e in ep),
            preempted=sum(e['event']=='preempt' for e in ep),resumed=sum(x['resumes'] for x in new),
            released=len(releases),active_at_long_arrival=active,wait_max=max(x['wait_dispatches'] for x in new),
            wait_ms_max=max(x['wait_ms'] for x in new))
        for group in ('short','long'):
            bucket=[x for x in new if x['cohort']==group]
            for k in ('wait_ms','wait_dispatches','eligible','kv','slots','window','other'):
                rec[group+'_'+k+'_max']=max(q[k] for q in bucket)
                rec[group+'_'+k+'_p95']=safe([q[k] for q in bucket],.95)
        stats.append(rec)
    return stats,reqs
def verify(out):
    assert read(out/'plan.json')==s.dry()
    logs=[];resource=[];problems=[];caps={};seqs=defaultdict(dict); audits=[];waits=[];audit_failures=[]
    for c in s.jobs():
        d=out/c['label']
        try:
            status=read(d/'status.json')
            assert read(d/'config.json')==c
            cmd=read(d/'command.json')
            limit=cmd.index('--port')+2
            assert s.rt.command(c,int(cmd[limit-1]))[1:]==cmd[1:limit]
            assert ('--profiler-config' in cmd)==c.get('torch_profile',False)
            boot=s.resources(c,d)
            cap=boot['reported_kv_tokens'][0]
            assert cap==caps.setdefault(c['capacity'],cap)
            resource.append(dict(label=c['label'],revision=c['revision'],blocks=c['capacity'],tokens=cap,
                graph_entries=boot['rlt_graphs_per_worker'][0] if c['auto'] else sum(boot['native_capture_counts'].values()) or None,
                native_counts=boot['native_capture_counts'],ready=boot['ready_seconds'],exit=status.get('exit')))
            if c['profile']=='performance':
                saved=[json.loads(x) for x in (d/'windows.jsonl').read_text().splitlines()] if c['names'] else []
                assert len(saved)==4*len(c['names'])
                for r in (-1,0,1,2):
                    for wi,name in enumerate(c['names']):
                        data=read(d/f'p{r+1}w{wi}.json')
                        raw=data['raw'];rec=s.stats(c,name,r,raw)
                        assert rec==saved.pop(0)
                        if r<0:continue
                        logs.append(rec)
                        seqs[(c['phase'],name,r,rec['input_sha'])][c['arm']]=[x['ids'] for x in raw]
                if c['community']:
                    for r in range(3):
                        for key in community.CASES:
                            row,seq=compact_bench(d/f'{key}-r{r+1}',key,r,c)
                            logs.append(row)
                            seqs[(c['phase'],key,r,row['input_sha'])][c['arm']]=seq
            else:
                a,b=dispatch(d,c)
                audits+=a;waits+=b
                if c['torch_profile'] and not any((d/'profile').glob('**/*trace*')):audit_failures.append((d.name,'profile trace missing'))
            assert 'error' not in status and status['exit']==0, status
        except Exception as ex:
            import traceback
            traceback.print_exc()
            (problems if c['profile']=='performance' else audit_failures).append((d.name,repr(ex)[:500]))
    diffs=[]
    compared=[]
    for (phase,name,r,sh),arms in seqs.items():
        wc=name in community.CASES
        for a,b in ([('A','F'),('A','G2'),('F','G2')] if wc else [('F','G1'),('F','G2'),('F','G3'),('G1','G2'),('G2','G3')]):
            if a not in arms or b not in arms:
                problems.append((name,'missing pair '+a+' '+b));continue
            count=0
            for i,(want,got) in enumerate(zip(arms[a],arms[b],strict=True)):
                if want==got:continue
                count+=1
                diffs.append(dict(phase=phase,workload=name,rep=r,ref=a,arm=b,request=i,
                    first_token=None if wc else next((t for t,(x,y) in enumerate(zip(want,got)) if x!=y),min(len(want),len(got))),
                    ref_len=want[1] if wc else len(want),len=got[1] if wc else len(got)))
            compared.append(dict(phase=phase,workload=name,rep=r,ref=a,arm=b,n=len(arms[a]),different=count,
                                 comparison='text+length' if wc else 'token IDs'))
    for fn,rows in [('windows',logs),('resources',resource),('observations',audits),('wait-requests',waits),('pairs',compared),('differences',diffs)]:
        emit(out/f'{fn}.csv',rows)
    report=dict(services=len(resource),windows=len(logs),unique=len(seqs),
                requests=sum(r['requests'] for r in logs),failed=sum(r['failed'] for r in logs),
                invalid=sum(r.get('invalid_lengths',0) for r in logs),
                output_tokens=sum(r['output_tokens'] for r in logs),problems=problems,audit_failures=audit_failures,
                observations=len(audits),admissions=len(waits),profile_files=[str(x.relative_to(out)) for x in out.glob('audit-G2/profile/**/*trace*')])
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    assert not problems and not audit_failures and len(logs)==330 and len(seqs)==93 and len(audits)==48 and not report['failed'] and not report['invalid']
