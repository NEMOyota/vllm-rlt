def cancel_control():
    base=json.loads(Path('t4forced/preempt_test.jsonl').read_text().splitlines()[0])['reference']
    history=base+[base[0],base[0]]
    for fixed in (False,True):
        for cancel in (False,True):
            label=('fixed' if fixed else 'free')+('abort' if cancel else 'natural')
            tag='cmatch'+label
            active=root/'cancel-gate';ready=root/'cancel-ready';queued=root/'cancel-queued'
            for f in (active,ready,queued):f.unlink(missing_ok=True)
            if fixed:control('history_probe',label,history)
            observe('cancelmatch-'+label)
            active.write_text(tag)
            def waitfile(path):
                for i in range(250):
                    if path.exists():return
                    time.sleep(.05)
                raise RuntimeError('timeout waiting for '+path.name)
            def victim():
                b=dict(model='inkling',prompt=prompt(3,64),max_tokens=96 if cancel else 5,temperature=0,seed=2414,ignore_eos=True,return_token_ids=True,request_id=tag+'s3',stream=True)
                ids=[]
                with requests.post(url+'/v1/completions',json=b,stream=True,timeout=(4,70)) as stream:
                    stream.raise_for_status()
                    for l in stream.iter_lines(chunk_size=1):
                        if l.startswith(b'data: {'):
                            ids.extend(json.loads(l[6:])['choices'][0].get('token_ids') or [])
                            if cancel and len(ids)>=5:break
                return ids
            try:
                with cf.ThreadPoolExecutor(5) as pool:
                    try:
                        pause()
                        try:
                            keep=[]
                            for j in range(3):
                                keep.append(pool.submit(complete,tag,j,prompt(j,64),80,2411+j));time.sleep(.05)
                            old=pool.submit(victim);time.sleep(.3)
                        finally:resume()
                        waitfile(ready);assert len(old.result(timeout=8))==5
                        new=pool.submit(complete,tag,4,prompt(4,64),18,2415)
                        waitfile(queued)
                        gate=json.loads(ready.read_text())
                    finally:active.unlink(missing_ok=True)
                    survivors=[t.result() for t in keep];replacement=new.result()
                write('matched_cancel',dict(label=label,gate=gate,survivors=survivors,replacement=replacement))
            finally:
                active.unlink(missing_ok=True);observe('off')
                if fixed:control('history_probe','off')
cancel_control()
