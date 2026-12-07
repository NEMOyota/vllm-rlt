def obs(m):
    r=requests.post(url+'/collective_rpc',json=dict(method='native_capture',args=[m]),timeout=60);r.raise_for_status()
for label in ('Padded','Physical'):
    obs(label)
    try:
        for live in (3,5,7):
            width=4 if live==3 else 8
            def one(i):
                count=5 if i<live or label=='Physical' else 1
                b=dict(model='inkling',prompt=prompt(i,32),max_tokens=count,temperature=0,ignore_eos=True,return_token_ids=True,allowed_token_ids=[42],request_id=f'witness{live}s{i}')
                r=requests.post(url+'/v1/completions',json=b,timeout=100);r.raise_for_status();assert r.json()['choices'][0]['token_ids']==[42]*count
            requests.post(url+'/pause',params=dict(mode='keep',clear_cache='false'),timeout=30).raise_for_status()
            with cf.ThreadPoolExecutor(width) as ex:
                jobs=[]
                try:
                    for i in range(width):jobs.append(ex.submit(one,i));time.sleep(.05)
                    time.sleep(.3)
                finally:requests.post(url+'/resume',timeout=30).raise_for_status()
                for j in jobs:j.result()
    finally:obs('off')
