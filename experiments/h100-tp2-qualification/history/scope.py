import concurrent.futures as cf
def scope():
    switch(True)
    for loops in (2,3):
        rpc('on-scope'+str(loops))
        try:
            def one(j):
                b=dict(model='inkling',prompt=prompt(j,32),max_tokens=5,temperature=0,ignore_eos=True,return_token_ids=True,request_id='scope'+str(loops)+'s'+str(j),vllm_xargs=dict(rlt_target_loops=loops))
                resp=requests.post(url+'/v1/completions',json=b,timeout=120);resp.raise_for_status()
                ids=resp.json()['choices'][0]['token_ids'];assert len(ids)==5;return ids
            requests.post(url+'/pause',params=dict(mode='keep',clear_cache='false'),timeout=30).raise_for_status()
            with cf.ThreadPoolExecutor(3) as ex:
                try:
                    jobs=[ex.submit(one,i) for i in range(3)];time.sleep(.4)
                finally:requests.post(url+'/resume',timeout=30).raise_for_status()
                save('scope-outputs.jsonl',[loops,[j.result() for j in jobs]])
        finally:rpc('off')
scope()
