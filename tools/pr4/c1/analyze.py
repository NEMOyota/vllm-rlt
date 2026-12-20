"""Offline: match launch correlations to worker pass labels. Retain raw phase data."""
import bisect
import collections
import csv
import gzip
import json
import math
import hashlib
import statistics
import sys
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def write(p, value):
    p.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n')

def table(p,data):
    if not data: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        for row in data:
            w.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in row.items()})

def union(spans):
    intervals=[]
    for a,b in sorted(spans):
        if b<=a:continue
        if intervals and intervals[-1][1]>=a:
            intervals[-1][1]=max(b,intervals[-1][1])
        else:intervals.append([a,b])
    return intervals

def length(intervals):
    return sum(b-a for a,b in intervals)

def quant(xs,q):
    if not xs:return None
    xs=sorted(xs)
    n=(len(xs)-1)*q
    return xs[int(n)]+(n-int(n))*(xs[math.ceil(n)]-xs[int(n)])

def gaps(spans):
    x=union(spans)
    return [b[0]-a[1] for a,b in zip(x,x[1:])]

def scale(a):return round(a,3)

def ops(folder,summary,meta):
    clock=read(folder/'clock.json')['events']
    req=read(folder/'request.json')
    origin=next(x[1] for x in clock if x[0]=='schedule')
    us=lambda t:(t-origin)/1000
    stamps={kind:[[us(a),us(b),v] for k,a,b,_,v in clock if k==kind] for kind in ('consume','mp_submit','schedule','commit')}
    steps=[x[2]['step'] for x in stamps['schedule']]
    n=len(steps)
    first=summary['first_decode']
    assert first==next(i for i,z in enumerate(steps) if not z[4])
    assert steps[first-1][5] and steps[first][0]=='prelude' and steps[first+1][0]=='core'
    assert stamps['schedule'][first+1][0]>=stamps['commit'][0][1]
    stampdrift=[((b-clock[0][2])-(m-clock[0][3]))/1e3 for k,a,b,m,v in clock]
    base=dict(work=meta['key'][:2],arm=meta['arm'])
    req_ms=[us(req['start']),us(req['end'])]
    first_state=stamps['schedule'][first][2]
    header=dict(**base,mp_prefill_coda_us=stamps['mp_submit'][first-1][0],receipt_us=stamps['consume'][first-1][0],
                commit_end_us=stamps['commit'][0][1],mp_prelude_us=stamps['mp_submit'][first][0],
                mp_core0_us=stamps['mp_submit'][first+1][0],committed_at_prelude=first_state['committed'],
                pending_at_prelude=first_state['pending'],prelude_minus_receipt_us=stamps['mp_submit'][first][0]-stamps['consume'][first-1][0],
                core_minus_commit_us=stamps['mp_submit'][first+1][0]-stamps['commit'][0][1],
                request_start_us=req_ms[0],request_end_us=req_ms[1],clock_drift_max_us=max(map(abs,stampdrift)))
    ranks=[]; phase_rows=[]; bridge_rows=[]; detail=[]; top=[]; spans=[]
    for file in sorted(summary['ranks'],key=lambda x:x['rank']):
        rank=file['rank']
        with gzip.open(folder/file['file'],'rb') as f:trace=json.load(f)
        ev=[x for x in trace.pop('traceEvents') if x['ph']=='X']
        delta=(trace['baseTimeNanoseconds']-origin)/1000
        ts=lambda x:x['ts']+delta
        rng=lambda x:(ts(x),ts(x)+x['dur'])
        marks=sorted((x for x in ev if x.get('cat')=='user_annotation' and x['name'].startswith('pr4/')),key=ts)
        assert len(marks)==n
        entries=[us(int(x['name'].split('/')[-1])) for x in marks]
        start=[ts(x) for x in marks]; end=[sum(rng(x)[1:]) for x in marks]
        errors=[a-b for a,b in zip(start,entries)]
        assert max(map(abs,errors))<50000
        owner={}; graph=collections.defaultdict(list); kernels=collections.defaultdict(list)
        tt=collections.defaultdict(list); misc=collections.defaultdict(list)
        sync=[]; unlinked=[]; phys=[]; graph_intervals=[]; streams=collections.defaultdict(collections.Counter)
        for x in ev:
            c=x.get('cat','')
            if c not in ('cuda_runtime','cuda_driver'):continue
            a,b=rng(x); name=x['name']
            if 'Synchronize' in name and 0<=a<=stamps['commit'][-1][1]:
                sync.append((a,b,name))
            i=bisect.bisect_right(start,a)-1
            if i>=0 and a<=end[i] and x['tid']==marks[i]['tid']:
                corr=x.get('args',{}).get('correlation')
                if corr is not None:owner[corr]=i
                if name=='cudaGraphLaunch':
                    graph[i].append((a,b));graph_intervals.append((a,b))
        for x in ev:
            c=x.get('cat','')
            if c not in ('kernel','gpu_memcpy','gpu_memset'):continue
            a,b=rng(x)
            i=owner.get(x.get('args',{}).get('correlation'))
            if i is None:
                unlinked.append((a,b,c));continue
            if c=='kernel':
                streams[i][str(x.get("args",{}).get("stream",x["tid"]))]+=1
                kernels[i].append((a,b));tt[(steps[i][4],x['name'])].append(x['dur'])
            else:misc[i].append((a,b,c))
            phys.append((a,b,c))
        assert all(kernels[i] for i in range(n)), [i for i in range(n) if not kernels[i]][:10]
        assert sum(map(len,kernels.values()))>=.99*file['kernels']
        timings=[]; batches=[]
        for i,z in enumerate(steps):
            k=kernels[i]; g=graph[i]; mm=misc[i]
            device=k+[(a,b) for a,b,c in mm]
            row=dict(**base,rank=rank,idx=i,op=z[0],start_token=z[1],tokens=z[2],depth=z[3],
                     phase='P' if z[4] else 'D',sample=z[5],
                     scheduler_us=stamps['schedule'][i][0],submission_us=stamps['mp_submit'][i][0],
                     rpc_return_us=stamps['mp_submit'][i][1],receipt_us=stamps['consume'][i][0],
                     worker_us=entries[i],worker_annotation_us=start[i],worker_end_us=end[i],
                     graph_launch_us=min((a for a,b in g),default=None),replays=len(g),
                     kernel_begin_us=min(a for a,b in k),kernel_end_us=max(b for a,b in k),
                     device_begin_us=min(a for a,b in device),device_end_us=max(b for a,b in device),
                     kernels=len(k),kernel_union_us=length(union(k)),copy_set_count=len(mm))
            timings.append(row)
            if first-5<=i<first+5:
                for a,b in k:batches.append((scale(a),scale(b),i))
        spans.append(timings)
        detail+=timings
        pre,pr,core=timings[first-1:first+2]
        bridge_rows.append(dict(**base,rank=rank,worker_prelude_us=pr['worker_us'],
                                prelude_graph_us=pr['graph_launch_us'],prelude_kernel_us=pr['kernel_begin_us'],
                                worker_core_us=core['worker_us'],core_graph_us=core['graph_launch_us'],
                                core_kernel_us=core['kernel_begin_us'],prefill_last_kernel_end_us=pre['kernel_end_us'],
                                prelude_last_kernel_end_us=pr['kernel_end_us'],
                                coda_to_prelude_us=pr['kernel_begin_us']-pre['kernel_end_us'],
                                prelude_to_core_us=core['kernel_begin_us']-pr['kernel_end_us'],
                                coda_to_core_us=core['kernel_begin_us']-pre['kernel_end_us'],
                                prelude_kernel_minus_receipt_us=pr['kernel_begin_us']-header['receipt_us'],
                                clock_mark_p50_us=quant(errors,.5),clock_mark_min_us=min(errors),
                                unlinked_kernels=sum(c=='kernel' for a,b,c in unlinked)))
        for phase,ix in [('P',range(first)),('D',range(first,n)),('All',range(n))]:
            k=[v for i in ix for v in kernels[i]]
            ms=[v for i in ix for v in misc[i]]
            mix=k+[(a,b) for a,b,c in ms]
            mg=union(mix)
            gap=gaps(mg)
            width=mg[-1][1]-mg[0][0]
            ss=[(a,b) for a,b,_ in sync if (phase=='All' or (phase=='P')==(a<header['receipt_us']))]
            phase_rows.append(dict(**base,rank=rank,phase=phase,passes=len(ix),kernel_events=len(k),
                streams=json.dumps(dict(sum((streams[i] for i in ix),collections.Counter())),sort_keys=True),
                cpu_worker_range_ms=sum(end[i]-start[i] for i in ix)/1000,
                cpu_graph_api_ms=sum(b-a for i in ix for a,b in graph[i])/1000,
                engine_schedule_ms=sum(stamps['schedule'][i][1]-stamps['schedule'][i][0] for i in ix)/1000,
                engine_submit_ms=sum(stamps['mp_submit'][i][1]-stamps['mp_submit'][i][0] for i in ix)/1000,
                engine_consume_ms=sum(stamps['consume'][i][1]-stamps['consume'][i][0] for i in ix)/1000,
                kernel_sum_ms=length(k)/1000,
                kernel_union_ms=length(union(k))/1000,device_span_ms=width/1000,activity_ms=length(mg)/1000,
                no_activity_ms=sum(gap)/1000,max_gap_us=max(gap,default=0),gap_over100=sum(x>=100 for x in gap),
                graph_calls=sum(len(graph[i]) for i in ix),copies=sum(c=='gpu_memcpy' for a,b,c in ms),
                copy_ms=sum(b-a for a,b,c in ms if c=='gpu_memcpy')/1000,sync_calls=len(ss),host_sync_union_ms=length(union(ss))/1000))
        for phase in [True,False]:
            totals=sorted(((sum(v),k,len(v)) for (pref,k),v in tt.items() if pref==phase),reverse=True)
            for total,key,num in totals[:16]:
                top.append(dict(**base,rank=rank,phase='P' if phase else 'D',name=key,count=num,sum_us=total))
        ranks.append(dict(rank=rank,workers=[(scale(entries[i]),scale(end[i])) for i in range(n)],
                 graphs=graph_intervals,sync=sync,activity=union((a,b) for a,b,c in phys),local_kernels=batches,
                 kernel_runs=union((a,b) for a,b,c in phys if c=='kernel'),copies=[(a,b) for a,b,c in phys if c!='kernel']))
        del ev,trace
    skews=[]
    for a,b in zip(*spans):
        dg=(a['graph_launch_us']-b['graph_launch_us']) if None not in (a['graph_launch_us'],b['graph_launch_us']) else None
        skews.append(dict(**base,idx=a['idx'],op=a['op'],phase=a['phase'],rank0_minus_rank1_worker_us=a['worker_us']-b['worker_us'],
                          rank0_minus_rank1_graph_us=dg,rank0_minus_rank1_first_kernel_us=a['kernel_begin_us']-b['kernel_begin_us']))
    for field,key in [('worker','rank0_minus_rank1_worker_us'),('graph','rank0_minus_rank1_graph_us')]:
        for phase in ['P','D','All']:
            values=[abs(v[key]) for v in skews if (v['phase']==phase or phase=='All') and v[key] is not None]
            for q in (50,95):header[f'{phase}_{field}_skew_p{q}_us']=quant(values,q/100)
    return dict(window=header,ranks=ranks,stamps=stamps,first=first),phase_rows,bridge_rows,detail,skews,top

def full(path,ctx,d):
    rows=[]; heavy=[]
    for file in sorted(d['ranks'],key=lambda a:a['rank']):
        with gzip.open(path/file['file'],'rb') as f:
            data=json.load(f)
        key=dict(work=ctx['key'][:2],arm=ctx['arm'],rank=file['rank'])
        shapes=collections.Counter()
        calls=collections.Counter()
        peak=peak_r=0
        mallocs=frees=bytes_out=bytes_in=0
        samples=[]
        for x in data['traceEvents']:
            cat=x.get('cat','')
            name=x.get('name','')
            args=x.get('args',{})
            if cat=='cpu_op' and args.get('Input Dims'):
                shapes[(name,str(args.get('Input Dims'))[:200])]+=1
            if cat=='python_function' and 'vllm_rlt/' in name:
                calls[name.split('vllm_rlt/')[-1]]+=1
            if name=='[memory]' and args.get('Device Type')==1:
                v=args['Bytes'];peak=max(peak,args.get('Total Allocated',0));peak_r=max(peak_r,args.get('Total Reserved',0))
                if v>0:mallocs+=1;bytes_in+=v
                else:frees+=1;bytes_out-=v
        del data
        rows.append(dict(**key,trace=file['file'],shape_ops=file['shapes'],stack_events=file['stacks'],
                         memory_events=file['memory'],gpu_alloc_calls=mallocs,gpu_free_calls=frees,
                         allocated_delta_bytes=bytes_in-bytes_out,positive_bytes=bytes_in,
                         max_observed_alloc_B=peak,max_observed_reserved_B=peak_r,
                         shape_groups=len(shapes),rlt_frames=sum(calls.values())))
        for (op,shape),nc in shapes.most_common(20):
            heavy.append(dict(**key,type='operator',op=op,detail=shape,count=nc))
        for name,nc in calls.most_common(20):
            heavy.append(dict(**key,type='stack',op=name,detail='',count=nc))
    return rows,heavy

def compress(trace):
    # The overview is binned. The local view retains exact start and end timestamps.
    import hashlib
    z=trace['window']
    binsize=250
    n=math.ceil((z['request_end_us']-z['request_start_us'])/binsize)
    for rank in trace['ranks']:
        bins=[0.0]*n
        for a,b in rank['activity']:
            a-=z['request_start_us']
            b-=z['request_start_us']
            for i in range(max(0,math.floor(a/binsize)),min(n,math.ceil(b/binsize))):
                bins[i]+=max(0,min(b,(i+1)*binsize)-max(a,i*binsize))
        rank['busy_us_per_250']=[round(v,2) for v in bins]
        del rank['activity'],rank['kernel_runs']
        rank['workers']=[[scale(a),scale(b)] for a,b in rank['workers']]
        rank['graphs']=[[scale(a),scale(b)] for a,b in rank['graphs']]
        for k in ('copies','sync'):
            rank[k]=[[scale(a),scale(b),*label] for a,b,*label in rank[k]]
    return trace

def aggregate(root,out,smoke=False,skip_full=False):
    out.mkdir(exist_ok=True,parents=True)
    data=collections.defaultdict(list)
    smry=[]
    pool=None
    futures={}
    if '--parallel' in sys.argv and not skip_full and '--client-only' not in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        pool=ProcessPoolExecutor(max_workers=4)
        for key in (['W1'] if smoke else ['W1','W3']):
            for a in ['F','G2']:
                q=root/('audit-'+a)/(key+'full')
                futures[q]=pool.submit(full,q,read(q/'context.json'),read(q/'passed.json'))
    for key in (['W1'] if smoke else ['W1','W3']):
        for arm in ['F','G2']:
            if '--client-only' in sys.argv:continue
            p=root/('audit-'+arm)
            loc=p/(key+'ops')
            if not loc.is_dir():raise FileNotFoundError(str(loc))
            r=ops(loc,read(loc/'passed.json'),read(loc/'context.json'))
            with gzip.open(out/(key+'-'+arm+'.json.gz'),'wb') as z:
                z.write(json.dumps(compress(r[0]),separators=(',',':')).encode())
            data['timeline'].append(r[0]['window'])
            for name,rows in zip(('phase','boundary','passes','skew','kernels'),r[1:]):data[name].extend(rows)
            print(key,arm,'ops analyzed',flush=True)
            if not skip_full:
                p=p/(key+'full')
                res=futures[p].result() if pool else full(p,read(p/'context.json'),read(p/'passed.json'))
                for name,rows in zip(('full','full-detail'),res):
                    data[name].extend(rows)
                print(key,arm,'full analyzed',flush=True)
        if smoke:continue
        for rep in [1,2,3]:
            texts=[]
            for arm in ['F','G2']:
                d=root/('main-'+arm)/f'{key}-c1-n8-r{rep}'
                b=read(d/'bench.json')
                ev=read(d/'evidence.json')
                assert b['completed']==8 and b['failed']==0 and ev['input_sha']==read(root/'frozen'/(key+'-c1-n8.json'))['digest']
                met={k:b[k] for k in ['output_throughput','request_throughput','duration','total_input_tokens','total_output_tokens','completed','failed']}
                for k in ['ttft','tpot','itl','e2el']:
                    for pct in [50,95,99]:
                        met[f'{k}{pct}']=b[f'p{pct}_{k}_ms']
                met['streams_127_itls']=sum(len(t)==127 for t in b['itls'])
                data['unprofiled'].append(dict(work=key,rep=rep,arm=arm,**met))
                assert len(b['generated_texts'])==len(b['itls'])==len(b['ttfts'])==len(b['latencies'])==8
                for idx,(ttft,itls,lat,txt) in enumerate(zip(b['ttfts'],b['itls'],b['latencies'],b['generated_texts'])):
                    clean=len(itls)==127 and abs(ttft+sum(itls)-lat)<1e-4
                    data['client'].append(dict(work=key,arm=arm,rep=rep,idx=idx,ttft_ms=1000*ttft,
                        intervals=len(itls),split_ok=clean,e2e_ms=lat*1000,
                        first_gap_ms=itls[0]*1000 if clean else None,tail_126_ms=sum(itls[1:])*1000 if clean else None,
                        tail_per_interval_ms=sum(itls[1:])*1000/126 if clean else None,
                        generated_text_sha256=hashlib.sha256(txt.encode()).hexdigest()))
                texts.append(b['generated_texts'])
            data['output-pairs'].append(dict(work=key,rep=rep,pairs=8,not_exact=sum(a!=b for a,b in zip(*texts))))
        for arm in ['F','G2']:
            r=[x for x in data['unprofiled'] if x['work']==key and x['arm']==arm]
            smry.append(dict(work=key,arm=arm,**{k:statistics.median(x[k] for x in r) for k in met}))
    if pool:pool.shutdown()
    for work in ['W1','W3'] if not smoke else []:
        clients={(r['arm'],r['rep'],r['idx']):r for r in data['client'] if r['work']==work}
        valid=[(r,i) for a,r,i in clients if a=='F' and all(clients[(arm,r,i)]['split_ok'] for arm in ('F','G2'))]
        for arm in ['F','G2']:
            usable=[clients[(arm,r,i)] for r,i in valid]
            fields={}
            for col in ['ttft_ms','first_gap_ms','tail_126_ms','tail_per_interval_ms','e2e_ms']:
                vals=[u[col] for u in usable]
                for stat,fn in [('mean',statistics.mean),('p50',statistics.median),('p95',lambda v:quant(v,.95))]:
                    fields[col+'_'+stat]=fn(vals) if vals else None
            data['components'].append(dict(work=work,arm=arm,matched=len(usable),total=24,**fields))
    for name,rows in data.items():table(out/(name+'.csv'),rows)
    if not smoke:table(out/'medians.csv',smry)


if __name__=='__main__':
    aggregate(Path(sys.argv[1]),Path(sys.argv[2]),'--smoke' in sys.argv,'--ops' in sys.argv)
