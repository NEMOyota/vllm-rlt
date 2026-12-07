def cost_waves():
    sets={3:[3,4],5:[5,8],7:[7,8],9:[9,12,16],17:[17,24,32],33:[33,48,64]}
    for context_len in (16,192):
        for live,buckets in sets.items():
            for bucket in [0,*buckets]:
                opt='eager' if not bucket else ('exact' if bucket==live else 'padded')
                control('decode_mask',[bucket] if bucket else [])
                switch(opt=='padded')
                tag=f'cost-{context_len}-{live}-{bucket}-{opt}'
                # The final prefill chunk must drain before earlier requests complete.
                outputs=8+(context_len*live+299)//300
                for attempt in range(3):
                    observe(tag)
                    try:
                        v=group(lambda j:complete(tag,j,prompt(j,context_len),outputs),live)
                        write('cost_outputs',[tag,attempt,outputs,v])
                    finally:observe('off')
                    measured=json.loads((root/(tag+'-r0.json')).read_text())
                    got={(r['op'],r['depth']) for r in measured if not r['prefill'] and r['live']==live and r['physical']==(bucket or live) and r['path']==('eager' if not bucket else 'graph')}
                    if len(got)==5:break
                    write('cost_missing',dict(tag=tag,attempt=attempt,outputs=outputs,observed=sorted(got)))
                    if attempt<2:
                        for f in root.glob(tag+'-r*.json'):f.rename(f.with_name('attempt'+str(attempt)+'-'+f.name))
                        outputs*=2
