# Run from client.py after normal benchmarks. Each row gets the same generated history.
def observe_forced():
    import concurrent.futures as cf
    for mode in ('Exact','Padded','Physical'):
        r=requests.post(url+'/collective_rpc',json=dict(method='decode_mask',args=['narrow' if mode=='Padded' else 'dense']),timeout=45);r.raise_for_status()
        switch(mode=='Padded')
        rpc('on-pad'+mode)
        try:
            for live in (3,5,7):
                width=4 if live==3 else 8
                tag='qualC'+str(live)
                def send(j):
                    count=5 if j<live or mode=='Physical' else 1
                    body=dict(model='inkling',prompt=prompt(j,32),max_tokens=count,ignore_eos=True,temperature=0,allowed_token_ids=[42],return_token_ids=True,request_id=tag+'s'+str(j))
                    v=requests.post(url+'/v1/completions',json=body,timeout=180);v.raise_for_status()
                    ids=v.json()['choices'][0]['token_ids'];assert ids==[42]*count;return ids
                requests.post(url+'/pause',params=dict(mode='keep',clear_cache='false'),timeout=30).raise_for_status()
                with cf.ThreadPoolExecutor(width) as ex:
                    jobs=[]
                    try:
                        for i in range(width):jobs.append(ex.submit(send,i));time.sleep(.05)
                        time.sleep(.3)
                    finally:requests.post(url+'/resume',timeout=30).raise_for_status()
                    save('forced.jsonl',[mode,live,[j.result() for j in jobs]])
        finally:rpc('off')
    switch(False)
if dense:observe_forced()
