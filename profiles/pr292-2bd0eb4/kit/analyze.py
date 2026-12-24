"""Reports are derived from exact HTTP rows and separate raw trace files."""
from measure292 import put,read,stats,compare_tokens,sha
from trace292 import process,plot,csvwrite
from pathlib import Path
from collections import Counter
import numpy as np
import json,sys,re,os,math
metrics=['output_tps','ttft_p50_ms','ttft_p95_ms','tpot_p50_ms','tpot_p95_ms','itl_p95_ms','e2e_p50_ms','e2e_p95_ms','first_gap_p95_ms']
def measured(root,plan,work):
    allrows=[];resource=[];checks=[];table={};flags=[]
    for s in plan['order']:
        folder=root/s
        gauges=[json.loads(r) for r in (folder/'gauges.jsonl').read_text().splitlines()]
        peak=max(round(x[1]*3071) for x in gauges)
        sample=read(folder/'observer-end.json')
        before=read(folder/'startup.json');after=read(folder/'end.json')
        srv=read(folder/'service.json');argv=read(folder/'command.json')
        assert '--distributed-executor-backend' not in argv['argv'] and '--profiler-config' not in argv['argv']
        assert all(not r['diagnostic_loaded'] for r in before+after)
        last=read(folder/'drained.json')
        for b,a in zip(before,after):
            resource.append(dict(session=s,rank=b['rank'],startup_s=srv['ready_s'],graph_entries=b['graphs'],
                gpu_graph_handles=sum(len(x[-1]) for x in b['graph_handles']),graph_full=len(b['full'])*5,graph_piecewise=len(b['piece'])*5,
                cache_blocks=b['cache_blocks'],peak_live_blocks_observed=peak,peak_allocated=a['mem']['peak_allocated'],
                peak_reserved=a['mem']['peak_reserved'],active_worker_rows_after=a['active_rows'],worker_loop_states_after=a['loop_states'],
                running_after=last['vllm:num_requests_running'],waiting_after=last['vllm:num_requests_waiting'],
                kv_after=round(last['vllm:kv_cache_usage_perc']*3071),last_poll=sample['final'][0],poll_gap_max_ms=sample['largest_poll_gap_ms']))
        for n,w in work.items():
            data=read(folder/'formal'/(n+'.json'))
            check=read(folder/'formal'/(n+'-drain.json'))
            assert data['work_sha']==sha(w)==plan['workloads'][n]['sha256']
            rows=data['raw'];m=stats(rows)
            assert m==data['http']
            lo=min(x['start'] for x in rows);hi=max(x['end'] for x in rows)
            occupied=max([round(x[1]*3071) for x in gauges if lo<=x[0]<=hi]+[0])
            if check['jit'] or m['failed'] or m['missing_metrics'] or not occupied:flags.append([s,n,len(check['jit']),m['failed'],m['missing_metrics'],occupied])
            allrows.append(dict(session=s,workload=n,peak_observed_blocks=occupied,jit=len(check['jit']),**m))
            table[s,n]=m
        assert not read(folder/'shutdown.json')['remaining']
    csvwrite(root/'windows.csv',allrows);csvwrite(root/'resources.csv',resource)
    for n in work:
        for k in metrics:
            by={s:table[s,n][k] for s in plan['order']}
            if any(v is None for v in by.values()):continue
            a1,b1,b2,a2=by.values()
            u=(b1/a1-1)*100;v=(b2/a2-1)*100
            overlap=max(min(a1,a2),min(b1,b2))<=min(max(a1,a2),max(b1,b2))
            checks.append(dict(workload=n,metric=k,**by,B1_minus_A1=b1-a1,B2_minus_A2=b2-a2,
               B1_vs_A1_pct=u,B2_vs_A2_pct=v,A_lo=min(a1,a2),A_hi=max(a1,a2),B_lo=min(b1,b2),B_hi=max(b1,b2),
               overlap=overlap))
    csvwrite(root/'pairs.csv',checks)
    print('OBSERVED',sum(x['complete'] for x in allrows),sum(x['output_tokens'] for x in allrows),'flags',flags)
    for row in checks:
        if row['metric'] in ['output_tps','itl_p95_ms']:
            print(row['workload'],row['metric'],*[round(row[k],2) for k in [*plan['order'],'B1_vs_A1_pct','B2_vs_A2_pct']],'overlap',row['overlap'])
    return dict(windows=len(allrows),requests=sum(x['requests'] for x in allrows),complete=sum(x['complete'] for x in allrows),
        outputs=sum(x['output_tokens'] for x in allrows),merged=sum(x['merged_requests'] for x in allrows),flags=flags,
        drained=all(not (x['waiting_after'] or x['running_after'] or x['kv_after']) for x in resource),
        version=plan['head'])
def diagnostic(root,work):
    dd=[root/'diag-A',root/'diag-B']
    token_data=read(root/'tokens.json')
    out=[]
    for j,(name,w) in enumerate(work.items()):
        for target in token_data[name]['targets']:
            i=target['i'];t=target['at0'];hist=target['prefix']
            for method in ('fixed','fork'):
                namebase=f'p292{method}{j}r{i:03}'
                for rank in (0,1):
                    key=namebase+f'-{rank}'
                    if not all((d/'logits'/(key+'.npy')).exists() for d in dd):
                        out.append(dict(method=method,work=name,i=i,rank=rank,missing=True));continue
                    vec=[np.load(d/'logits'/(key+'.npy'),allow_pickle=False) for d in dd]
                    shape=[read(d/'logits'/(key+'.json')) for d in dd]
                    delta=np.abs(vec[1]-vec[0]);a,b=target['tokens'][:2]
                    finite=all(np.isfinite(x).all() for x in vec)
                    history=method=='fixed' or all(read(d/f'fork-{name}.json')[i]['ids'][:t]==hist for d in dd)
                    equal_geometry=all(shape[0][k]==shape[1][k] for k in ('index','position','shape','slot','live','width','positions','batch_ids'))
                    out.append(dict(method=method,work=name,i=i,rank=rank,at0=t,stable=target['stable_fork'],tokens=target['tokens'],
                           history=history,same_row_geometry=equal_geometry,finite=finite,exact=bool(np.array_equal(*vec)),
                           linf=float(np.nanmax(delta)) if finite else None,argmax=[int(v.argmax()) for v in vec],
                           margin=[float(np.diff(np.partition(v,-2)[-2:])[0]) for v in vec] if finite else None,
                           scores=[[float(v[q]) for q in sorted(set(target['tokens']))] for v in vec] if finite else None))
    put(root/'logit-comparison.json',out)
    print('LOGITS',len(out),'missing',sum(bool(x.get('missing')) for x in out))
    compare=[];signals={}
    for rank in (0,1):
        aa,bb=[read(d/f'worker-proof-{rank}.json') for d in dd]
        assert len(aa)==len(bb)==640
        counts=Counter()
        for k,(a,b) in enumerate(zip(aa,bb)):
            assert a['step']==b['step']
            for field in ('hidden','sample_hidden','logits','states'):
                if field not in a and field not in b:continue
                x,y=a.get(field,{}),b.get(field,{})
                if field!='states':x={field:x};y={field:y}
                for key in set(x)|set(y):
                    l,r=x.get(key,{}),y.get(key,{})
                    same=bool(l and r and l['sha']==r['sha'])
                    eq_slots=l.get('slots')==r.get('slots')
                    finite=bool(l.get('finite') and r.get('finite'))
                    counts[f'{field}_comparisons']+=1
                    counts[f'{field}_exact']+=int(same)
                    counts[f'{field}_finite']+=int(finite)
                    counts[f'{field}_dtype_{l.get("dtype")}/{r.get("dtype")}']+=1
                    if not (same and eq_slots and finite):
                        compare.append(dict(rank=rank,step=k,field=field,owner=key,same=same,slot=eq_slots,finite=finite))
        signals[rank]=counts
        print('PROOF',rank,dict(counts))
    put(root/'tensor-checks.json',dict(proof=signals,exceptions=compare))
    return dict(fork_vectors=len(out),missing_vectors=sum(bool(x.get('missing')) for x in out),tensor_flags=len(compare))
def main(root):
    plan=read(root/'contract.json');work=read(root/'waves.json')
    verdict=measured(root,plan,work)
    assert compare_tokens(root,work,plan['pairs']+plan['repeat_pairs'])==read(root/'tokens.json')
    verdict.update(diagnostic(root,work))
    verdict['fail_stop']=read(root/'fail-B'/'fail-stop.json')['passed']
    for arm in 'AB':verdict['paths_'+arm]=read(root/f'diag-{arm}'/'paths-count.json')
    a,b=process(root)
    plot(a,b,root/'timeline.png')
    put(root/'verification.json',verdict)
    print('REPORTED',verdict)
if __name__=='__main__':main(Path(sys.argv[1]))
