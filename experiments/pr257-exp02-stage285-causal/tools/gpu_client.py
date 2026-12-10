import json,os,sys,time
from pathlib import Path
ns={}
for f in ('client-b.py','workloads.py'):
    exec(compile(Path(f).read_bytes(),f,'exec'),ns)

response=ns['post']('/collective_rpc',json=dict(method='arm_boundary',args=[]))
print(response,flush=True)
assert sorted(int(v['rank']) for v in response['results'])==[0,1,2,3]
from state_wave import fixed
from threading import Thread
# Install only the bounded recorder, without altering the original prompt function or wave.
ns['rpc']=lambda mode: None
def delayed():
    import concurrent.futures
    def req(j):
        return ns['post']('/v1/completions',json=dict(model='inkling',prompt=ns['prompt'](j,8 if j<5 else 1),max_tokens=88,ignore_eos=True,temperature=0,allowed_token_ids=[42],seed=2411+j,return_token_ids=True,request_id=f'qualC8s{j}'),timeout=150)
    pool=concurrent.futures.ThreadPoolExecutor(8)
    ns['pause']()
    for j in range(5):
        pool.submit(req,j);time.sleep(.018)
    time.sleep(.25);ns['resume']()
    for _ in range(1000):
        if all((Path('data')/f'add-controls-{i}').exists() for i in range(4)):break
        time.sleep(.05)
    for j in range(5,8):
        pool.submit(req,j);time.sleep(.018)
    time.sleep(.3);(Path('data')/'controls-submitted').touch()
    pool.shutdown()
if os.environ.get('DELAY_CONTROLS')=='1':
    t=Thread(target=delayed,daemon=True)
else:
    t=Thread(target=fixed,args=(ns,'Recovery',8,[8]*5+[int(os.environ.get('CONTROL_LENGTH','8'))]*3,[88]*8),daemon=True)
t.start()
for _ in range(1800):
    if all((Path('data')/f'end-{r}').exists() for r in range(4)):break
    if not t.is_alive():raise RuntimeError('request finished before boundary')
    time.sleep(.1)
else:raise TimeoutError('stage 285')
if list(Path('data').glob('error-*.txt')): os._exit(2)
os._exit(0)
