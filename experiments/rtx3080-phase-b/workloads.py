def control(method,*args):
    return post('/collective_rpc',json=dict(method=method,args=args))
def switch(on):return control('padding',on)
def setup_mode(mode):
    if 'native' in arm:return
    control('decode_mask','dense' if mode=='B' else 'narrow')
    switch(mode=='C')
def save(name,v):
    with (root/name).open('a') as f:print(json.dumps(v),file=f)
def public_trace(c,i):
    import csv,datetime
    rows=[]
    with open('azure-first.csv') as f:
        for pos,r in enumerate(csv.DictReader(f)):
            l,n=int(r['ContextTokens']),int(r['GeneratedTokens'])
            if 1<=l<=1024 and 2<=n<=96:
                rows.append((pos,datetime.datetime.fromisoformat(r['TIMESTAMP'][:26]).timestamp(),l,n))
    start=92*(i+1);subset=rows[start:start+c]
    with cf.ThreadPoolExecutor(c) as ex:
        tasks=[];clock=time.monotonic()
        for j,(pos,ts,l,n) in enumerate(subset):
            # Retain the relative arrival pattern, compress its full span to 1 second.
            offset=(ts-subset[0][1])/max(subset[-1][1]-subset[0][1],1e-8)
            time.sleep(max(0,clock+offset-time.monotonic()))
            tasks.append(ex.submit(req,'azure'+str(i)+'c'+str(c),j,prompt(pos,l),n,True))
        return [f.result() for f in tasks],[(pos,l,n,ts-subset[0][1]) for pos,ts,l,n in subset]
def serving(modes,suite):
    for i in (-1,0,1,2):
        for mode in (modes if i%2 else list(reversed(modes))):
            setup_mode(mode)
            for c in (8,16,32,64,128):
                if c==128 and i==-1:print('checking C128',flush=True)
                v=scenario(c,i)
                write('waves',dict(mode=mode,suite=suite,case='mixed' if c==8 else 'dynamic',c=c,i=i,requests=v))
                if suite in ('budget','fixed-all') and c!=128:
                    v,records=public_trace(c,i)
                    write('waves',dict(mode=mode,suite=suite,case='azure',c=c,i=i,requests=v,source=records))
def tracing(mode):
    setup_mode(mode)
    for c in (16,32,64,128):
        tag=f'{mode}-width{c}';observe(tag)
        try:
            v=group(lambda j:complete(tag,j,prompt(j,3),2+j%17),c)
            write('traced_outputs',[tag,v])
        finally:observe('off')
    # Trace a public arrival window outside all timed waves.
    tag=mode+'-azure';observe(tag)
    try:public_trace(32,0)
    finally:observe('off')
def scheduler_preemption():
    for mode in ('C','A'):
        setup_mode(mode)
        for temp in (0,.85):
            def wave(label):
                return group(lambda j:complete(label+mode+str(int(temp*100)),j,prompt(j,64),96,2411+j,temp),3)
            baseline=wave('preemptref');resumed=wave('preempttest')
            write('preempt_test',dict(mode=mode,temp=temp,reference=baseline,resumed=resumed,frozen=None,mechanism='replay-safe scheduler preemption after at least five committed outputs'))
def native_costs():
    for width in (3,9,33):
        label=f'w{width}'
        control('native_diag',label)
        try:
            v=group(lambda j:complete('natcost'+label,j,prompt(j,7),10),width)
            write('native_cost_outputs',[label,v])
        finally:control('native_diag','off')
def rng_witness():
    for label,shrink in [('shrink',True),('physical',False)]:
        control('rng_capture',label)
        try:
            result=group(lambda j:complete('rng'+label,j,prompt(j,32),1 if shrink and j>=3 else 12,451+j,.85),4)
            write('rng_outputs',dict(label=label,ids=result))
        finally:control('rng_capture','off')

def transitions():
    control('decode_mask',[1,2,4,8,16]);switch(True)
    observe('transitions')
    try:
        for j,n in enumerate([3,17,3]):
            v=group(lambda i:complete('edge'+str(j),i,prompt(i,12),2+i%17),n)
            write('transitions_outputs',[j,v])
    finally:observe('off')

def cancel_with_survivors():
    baseline=group(lambda j:complete('survref',j,prompt(j,48),80,252+j),3)
    def abort(i):
        body=dict(model='inkling',prompt=prompt(i,48),max_tokens=512,stream=True,return_token_ids=True,ignore_eos=True)
        with requests.post(url+'/v1/completions',json=body,stream=True,timeout=90) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if line.startswith(b'data: {') and json.loads(line[6:])['choices'][0].get('token_ids'):return time.time()
            raise ValueError('empty stream before abort')
    marks=[threading.Event() for _ in range(3)]
    with cf.ThreadPoolExecutor(8) as pool:
        pause()
        try:
            alive=[pool.submit(complete,'survivor',j,prompt(j,48),80,252+j,0,True,marks[j]) for j in range(3)]
            time.sleep(.25)
        finally:resume()
        if not all(e.wait(45) for e in marks):raise RuntimeError('no live survivor')
        aborted=[pool.submit(abort,j+4) for j in range(3)]
        abort_ts=[a.result() for a in aborted]
        replacements=[pool.submit(complete,'replacement',j,prompt(j+4,48),16,33+j) for j in range(3)]
        restored=[a.result() for a in replacements];survived=[a.result() for a in alive]
    write('replacement',dict(abort_ts=abort_ts,reference=baseline,survivors=survived,replacements=restored,metrics=metric()))
def dispatch():
    write('info',observe('info'))
    (root/'cache-metrics.txt').write_text('\n'.join(l for l in requests.get(url+'/metrics',timeout=10).text.splitlines() if l.startswith('vllm:cache_config_info')))
    if arm.endswith('cancel-control'):
        setup_mode('C');checked('matched cancellation',lambda:exec(Path('cancel-control.py').read_text(),globals()))
    elif arm.endswith('force-detail'):
        checked('matched recomputation histories',lambda:exec(Path('force-detail.py').read_text(),globals()))
    elif arm.endswith('forced'):
        checked('controlled scheduler preemption',scheduler_preemption)
        if arm[1]=='2':checked('matched recomputation histories',lambda:exec(Path('force-detail.py').read_text(),globals()))
    elif arm.startswith('reference-fixed') or arm=='pair01-reference-tp2':
        data=Path('pair01-reference-tp2/waves.jsonl')
        premeasured=False
        if arm=='reference-fixed-tp2' and Path('pair01-reference-tp2/ready').exists():
            for _ in range(80):
                if data.exists():
                    try:rows=[json.loads(line) for line in data.read_text().splitlines() if line]
                    except ValueError:rows=[]
                    premeasured=len(rows)==36 and {r['i'] for r in rows}=={-1,0,1,2}
                if premeasured or Path('pair01-reference-tp2/failures.jsonl').exists():break
                time.sleep(2)
        if premeasured:write('baseline_source',dict(arm='pair01-reference-tp2',paired_candidate='pair01-t2fixedsparse',windows=36))
        else:checked('phase A fixed KV reference',lambda:serving(['C'],'fixed-all'))
    elif 'fixed' in arm:
        modes=['D'] if 'native' in arm else (['B'] if 'dense' in arm else ['A','C'])
        checked('serving with fixed blocks',lambda:serving(modes,'fixed-all'))
        if 'native' in arm:checked('native kernel diagnostic',native_costs)
    elif 'pressure' in arm:
        setup_mode('C')
        checked('rng inputs',rng_witness)
        hooked=False
        try:
            try:control('ownership',True);hooked=True
            except Exception as e:write('failures',dict(test='ownership start',message=str(e)))
            checked('soak',soak)
        finally:
            if hooked:checked('ownership end',lambda:control('ownership',False))
        checked('slots after soak',slots)
    elif 'cost' in arm:
        exec(Path('cost-waves.py').read_text(),globals())
        cost_waves()
    elif 'sync' in arm:
        setup_mode('C');checked('stochastic',stochastic);checked('rng inputs',rng_witness);checked('slots',slots);checked('short depth',lambda:exec(Path('scope.py').read_text(),globals()))
    else:
        modes=['D'] if 'native' in arm else (['B'] if 'dense' in arm else ['A','C'])
        checked('serving',lambda:serving(modes,'budget'))
        for m in modes:checked('tracing '+m,lambda:tracing(m))
        checked('sampling',stochastic)
        if 'native' not in arm:
            checked('lifecycle',slots);checked('overlapping cancellation',cancel_with_survivors)
        if 'native' in arm:
            checked('native forced logits',lambda:exec(Path('native-witness-b.py').read_text(),globals()))
        if 'dense' in arm:
            checked('fixed KV',lambda:serving(['A','B','C'],'same-kv'))
            globals()['dense']=True
            checked('forced state',lambda:exec(Path('forced.py').read_text(),globals()))
        if 'sparse' in arm:
            setup_mode('C');checked('graph transitions',transitions);checked('short depth',lambda:exec(Path('scope.py').read_text(),globals()))
