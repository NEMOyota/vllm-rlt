"""Reduce raw Kineto events, using wall-aligned unions across both devices."""
import gzip,json,math,time,sys,os,csv,statistics
from collections import Counter,defaultdict
from pathlib import Path
from measure292 import put,read,quant
def clip(xs,lo,hi):
    return [(max(a,lo),min(b,hi)) for a,b in xs if b>lo and a<hi]
def union(xs):
    seq=[]
    for a,b in sorted(xs):
        if not seq or a>seq[-1][1]:seq.append([a,b])
        elif b>seq[-1][1]:seq[-1][1]=b
    return seq
def dur(xs):
    return sum(b-a for a,b in union(xs))
def csvwrite(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def summarize(d,fixture=False):
    clock=read(d/('clock.json' if fixture else 'clock-ops.json'))['events']
    scheduled=[x for x in clock if x[0]=='schedule']
    steps=[x[-1]['step'] for x in scheduled]
    long=len(steps)==55
    assert len(steps)==(40 if fixture else 55 if long else 640)
    assert steps[5][1]==(512 if long else 128)
    start=scheduled[0][1]; offset=lambda x:(x-start)/1e6
    end=offset([x[2] for x in clock if x[0]=='consume'][-1])
    split=offset([x[2] for x in clock if x[0]=='commit'][0])
    phases=[('Prefill',0.,split),('Decode',split,end)]
    block=3 if fixture else 1 if long else 32
    z0=offset(scheduled[5*block][1]);z1=offset(scheduled[5*(block+3)][1])
    stacks=defaultdict(list)
    for event,a,b,_,meta in clock:
        if event in ('schedule','consume','rpc','commit'):
            stacks[event].append([offset(a),offset(b)])
    traces=sorted((d if fixture else d/'profile').glob('*.pt.trace.json.gz'))
    assert len(traces)==2
    counters={};all_rows=[];prep=defaultdict(list);trackmap={};files=[];all_intervals=[]
    gpu_traces={}
    for p in traces:
        with gzip.open(p,'rb') as f:doc=json.load(f)
        events=doc['traceEvents']
        origin=(doc['baseTimeNanoseconds']-start)/1e6
        key='pr4/' if fixture else 'pr292/'
        marks=sorted((x for x in events if x.get('cat')=='user_annotation' and x['name'].startswith(key)),key=lambda x:x['ts'])
        assert len(marks)==len(steps),(len(marks),len(steps))
        rank=int(marks[0]['name'].split('/')[1]);assert rank not in gpu_traces
        for x,s in zip(marks,steps):
            _,r,op,pos,n,depth,pref,ts=x['name'].split('/')
            assert int(r)==rank and [op,int(pos),int(n),int(depth),bool(int(pref))]==s[:5]
            assert abs((doc['baseTimeNanoseconds']-int(ts))/1e3+x['ts'])<50000
        ncat=Counter(x.get('cat') for x in events)
        assert ncat['cpu_op'] and ncat['kernel'] and not ncat['python_function']
        assert not any(x.get('name')=='[memory]' or (x.get('cat')=='cpu_op' and x.get('args',{}).get('Input Dims')) for x in events)
        files.append(dict(rank=rank,name=p.name,size=p.stat().st_size,cats={str(k):v for k,v in ncat.items()},markers=len(marks)))
        gpu_traces[rank]=defaultdict(list)
        data=gpu_traces[rank]
        main_tid=Counter(x['tid'] for x in marks).most_common(1)[0][0]
        for x in events:
            c=x.get('cat')
            if c not in ('kernel','gpu_memcpy','gpu_memset','cuda_runtime','cuda_driver','cpu_op','user_annotation') or 'dur' not in x:continue
            n=x['name']
            a=origin+x['ts']/1e3; b=a+x['dur']/1e3
            if a>=end or b<=0:continue
            args=x.get('args',{})
            if c in ('kernel','gpu_memcpy','gpu_memset'):
                stream=int(args.get('stream',x['tid']))
                data['device'].append((a,b))
                data['stream'+str(stream)].append((a,b))
                if c=='kernel':
                    data['kern'].append((a,b));data['knames'].append((a,b,n))
                elif c=='gpu_memcpy':
                    direction=next((k for k in ('HtoD','DtoH','DtoD','PtoP') if k in n),'other')
                    data['copies'].append((a,b,direction,int(args.get('bytes',0))))
            elif c in ('cuda_runtime','cuda_driver'):
                data['rt'].append((a,b))
                if 'Synchronize' in n:data['sync'].append((a,b))
                if 'StreamWaitEvent' in n:data['wait'].append((a,b))
                if 'GraphLaunch' in n:data['graph'].append((a,b))
                if 'LaunchKernel' in n:data['launch'].append((a,b))
                data['runtime_names'].append((a,b,n))
            elif c=='user_annotation' and n.startswith(key):
                data['worker'].append((a,b))
                if '/core/' in n:data['core'].append((a,b))
            elif c=='cpu_op' and x['tid']==main_tid:data['cpu'].append((a,b))
        if not fixture:
            worker=read(d/f'worker-ops-{rank}.json')
            for x in worker:
                for name,aa,bb in x['prep']:
                    data['prep'].append((offset(aa),offset(bb)))
        streams=sorted([k for k in data if k.startswith('stream')],key=lambda k:-dur(data[k]))
        trackmap[rank]=dict(tid=main_tid,streams=streams)
        for k in ['worker','core','cpu','prep','rt','device','sync','kern',*streams]:
            stacks[f'{rank}/{k}']=union(clip(data[k],0,end))
        del doc,events,marks
    for phase,lo,hi in phases:
        for ranks in ((0,1),(0,),(1,)):
            def combine(what):return [row for r in ranks for row in gpu_traces[r][what]]
            def n(what):return sum(lo<=a<hi for a,b in combine(what))
            def length(what):return dur(clip(combine(what),lo,hi))
            active=union(clip(combine('device'),lo,hi))
            gap=[(a[1],b[0]) for a,b in zip([[lo,lo]]+active,active+[[hi,hi]]) if b[0]>a[1]]
            copies=Counter()
            for a,b,direction,size in combine('copies'):
                if lo<=a<hi:copies[direction]+=size
            htimes={}
            for key in ('runtime_names','knames'):
                names=defaultdict(list)
                for a,b,name in combine(key):
                    if a<hi and b>lo:names[name].append((max(lo,a),min(hi,b)))
                htimes[key]=sorted([[name[:200],dur(v),len(v)] for name,v in names.items()],key=lambda x:-x[1])[:8]
            label='both' if len(ranks)==2 else str(ranks[0])
            counters[f'{phase}-{label}']=htimes
            all_rows.append(dict(phase=phase,ranks=label,wall_ms=hi-lo,kernel_busy_ms=length('kern'),
                    idle_gap_ms=hi-lo-length('device'),inner_gaps_ms=sum((b-a) for a,b in gap if a>lo and b<hi),
                    max_gap_ms=max((b-a for a,b in gap),default=0),
                    kernels=n('kern'),cudaGraphLaunch=n('graph'),cudaLaunchKernel=n('launch'),
                    host_rpc=sum(lo<=a<hi for a,b in stacks['rpc']),host_rpc_ms=dur(clip(stacks['rpc'],lo,hi)),
                    sync_calls=n('sync'),sync_ms=length('sync'),device_wait_events=n('wait'),
                    worker_union_ms=length('worker'),prep_union_ms=length('prep'),cpu_op_ms=length('cpu'),runtime_ms=length('rt'),
                    h2d_bytes=copies['HtoD'],d2h_bytes=copies['DtoH'],d2d_bytes=copies['DtoD']))
    assert len(stacks['0/device']) and len(stacks['1/device'])
    return dict(long=long,label=(read(d/'contract.json')['commit']['commit'][:7] if (d/'contract.json').exists() else d.name),wall=end,split=split,zoom=[z0,z1],tracks=stacks,meta=trackmap,rows=all_rows,files=files,tops=counters)
def plot(a,b,dest):
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new('RGB',(2440,1920),'white')
    draw=ImageDraw.Draw(im)
    ink='#102b43';muted='#48667a';teal='#007970';red='#b34722';gold='#d1781c'
    fonts={}
    def font(size,bold=False):
        k=size,bold
        if k not in fonts:
            f='DejaVuSans'+('-Bold' if bold else '')+'.ttf'
            try:fonts[k]=ImageFont.truetype(f,size)
            except OSError:
                choices=list(Path('/usr/share/fonts').rglob(f))
                if choices:fonts[k]=ImageFont.truetype(str(choices[0]),size)
                else:fonts[k]=ImageFont.load_default(size=size)
        return fonts[k]
    def text(x,y,s,size=22,color=ink,bold=False,anchor='la'):
        draw.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
    def box(x0,y0,x1,y1,c,w=3):
        draw.rectangle((x0,y0,x1,y1),outline=c,width=w)
    text(64,32,'PR #292    /    TP2 dispatch and Core input reuse',44,ink,True)
    long=a['long'];assert b['long']==long
    lengths='2048 in / 8 out' if long else '128 in / 128 out'
    gpu=os.getenv("TRACE_GPU","2 x H100 SXM")
    text(66,98,f'Inkling-2 Mini VarLoop   |   {gpu}   |   BF16 activations and KV   |   {lengths}   |   Separate warmed profiles',25,muted)
    x0,x1=358,2366
    for idx,(yy,width,heading) in enumerate([(166,max(a['wall'],b['wall'])*1.015,'Full request, aligned to first scheduler dispatch'),
                 (974,max(a['zoom'][1]-a['zoom'][0],b['zoom'][1]-b['zoom'][0])*1.015,'Prefill detail, aligned to the second 512-token chunk' if long else 'Decode detail, aligned to Prelude for output 33')]):
        text(64,yy,heading,32,ink,True)
        text(x1,yy+6,'Time from alignment point (ms)',23,muted,False,'ra')
        for i, obj in enumerate((a,b)):
            tag=obj['label']
            arm={'1cc7895':'A','02265f1':'B','16616e5':'C','4cb05ec':'X'}.get(tag,'')
            name=(arm+'    '+tag).strip()
            start=obj['zoom'][0] if idx else 0
            xpos=lambda t:x0+(t-start)*(x1-x0)/width
            y=yy+85+338*i
            tr=obj['tracks']; rows=obj['rows']
            colour=teal if i else '#364f96'
            text(65,y-10,name,25,colour,True)
            if idx:
                prep=dur(clip(tr['0/prep'],start,obj['zoom'][1]))
                rpcs=len([1 for x,_ in tr['rpc'] if start<=x<obj['zoom'][1]])
                text(x0,y-8,("Three prefill chunks" if long else "Three decode tokens")+f"     {rpcs} RPCs      Rank 0 input + attention preparation {prep:.3f} ms",23,colour,True)
            else:
                text(x0,y-8,f"{obj['wall']:.2f} ms total      First sample at {obj['split']:.2f} ms      {len(tr['rpc'])} RPCs      Both GPUs idle for {sum(r['idle_gap_ms'] for r in rows if r['ranks']=='both'):.2f} ms",23,colour,True)
            sy=y+38
            labels=[('Engine RPC','rpc','#9d4696'),('R0  worker CPU','0/worker',colour),('R0  input + attn','0/prep',red),
                    ('R0  CUDA runtime','0/rt','#548cba'),('R0  main GPU '+obj['meta'][0]['streams'][0].replace('stream','s'),'0/'+obj['meta'][0]['streams'][0],teal),
                    ('R0  all GPU streams','0/device','#158d8a'),('R1  worker CPU','1/worker',colour),('R1  CUDA runtime','1/rt','#548cba'),
                    ('R1  main GPU '+obj['meta'][1]['streams'][0].replace('stream','s'),'1/'+obj['meta'][1]['streams'][0],teal),('R1  all GPU streams','1/device','#158d8a')]
            for k,(lab,key,c) in enumerate(labels):
                cy=sy+k*25
                text(68,cy-3,lab,19,muted)
                draw.rectangle((x0,cy,x1,cy+16),fill='#f0f4f8')
                for lo,hi in clip(tr[key],start,obj['zoom'][1] if idx else obj['wall']):
                    draw.rectangle((xpos(lo),cy,xpos(hi),cy+16),fill=c)
            for tick in range(9):
                x=x0+(x1-x0)*tick/8
                draw.line((x,sy-3,x,sy+246),fill='#c1cfd9',width=1)
                text(x,sy+247,format(width*tick/8,'.1f'),18,muted,False,'ma')
            if not idx:
                xe=xpos(obj['split']);draw.line((xe,sy-6,xe,sy+247),fill=gold,width=4)
                box(x0-3,sy-5,xe+1,sy+247,gold)
                text(x1,y-7,'Decode after marker',19,gold,True,'ra')
            else:
                end=xpos(obj['zoom'][1]);box(x0-4,sy-5,end,sy+21,'#9d4696')
                cores=clip(tr['0/core'],start,obj['zoom'][1])
                if cores:
                    lo,hi=cores[0]
                    xl=xpos(lo);xr=xpos(hi)
                    box(xl,sy+21,max(xr,xl+8),sy+72,red,3)
                    draw.line((xl-48,sy+112,xl,sy+70),fill=red,width=4)
                    draw.polygon([(xl,sy+67),(xl-15,sy+71),(xl-1,sy+83)],fill=red)
    what='chunks' if long else 'tokens'
    text(66,1758,f'Orange marks the first sample commit. Purple boxes cover dispatches for the same three {what}. Arrows point to the first Core pass.',23,ink,True)
    text(66,1800,'Input time covers prepare_inputs and prepare_attn on the worker thread. GPU idle excludes active kernels, copies and memsets on either rank.',23,muted)
    text(66,1840,'Each panel uses the same time scale for both runs. Worker and device activity overlap. Trace durations include diagnostic overhead.',23,muted)
    im.save(dest,optimize=True)
def process(out,fixture=False):
    a,b=[summarize(d,fixture) for d in ([out/'audit-F'/'W1ops',out/'audit-G2'/'W1ops'] if fixture else [out/'diag-A',out/'diag-B'])]
    if not fixture:
        for arm,obj in zip('AB',(a,b)):
            put(out/f'trace-{arm}.json',{k:v for k,v in obj.items() if k!='tracks'})
        csvwrite(out/'profile.csv',[dict(phase=x['phase'],ranks=x['ranks'],metric=k,A=v,B=y[k],B_minus_A=y[k]-v)
            for x,y in zip(a['rows'],b['rows']) for k,v in x.items() if k not in ('phase','ranks')])
    return a,b
if __name__=='__main__':
    root=Path(sys.argv[1]);fixture='--fixture' in sys.argv
    a,b=process(root,fixture);plot(a,b,Path(sys.argv[2]) if fixture else root/'timeline.png')
