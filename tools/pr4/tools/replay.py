"""Reproduce policy decisions against real scheduler/allocator with deterministic CPU receipts."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter, deque
from tests.plugin.conftest import scheduler_config_factory
from tests.plugin._scheduler_helpers import request, complete, aborted
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.scheduler import LoopScheduler
from dispatch_probe import DispatchProbe
mk = scheduler_config_factory.__wrapped__()
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
modes={'base':None} if sys.argv[2]=='base' else {'legacy':'legacy','g1':'lookahead','g2':None,'explicit-g2':'running_first','g3':'shared_prefill'}
scenes=dict(
    blocking=[(0,56,8),(1,4,8),(2,3,8)],
    stagger=[(0,56,6),(1,54,6),(3,17,7),(8,4,8),(10,3,6)],
    backlog=[(0,51,5)]*11+[(0,3,5)]*5,
    longrefill=[(i*7,45,7) for i in range(18)]+[(8,4,6),(19,4,5)],
    shortrefill=[(0,56,7)]+[(i*3,5,8) for i in range(24)],
    active=[(0,4,22),(0,8,22)]+[(9,46,5)]*8,
    mixed=[(0,16,6),(0,12,5),(2,51,7),(3,4,6)],
    pressure=[(0,8,19)]*7,
    terminal=[(0,12,8),(0,10,6),(12,3,4)])
def run(mode,scene):
    sy=mode=='sync'
    policy='priority' if mode=='priority' else 'fcfs'
    strategy=modes.get(mode)
    cfg,kv=mk(async_scheduling=not sy, policy=policy,max_num_seqs=8,
        max_num_batched_tokens=16,max_model_len=80,num_kv_blocks=24 if scene=='pressure' else 256,
        additional_config={'rlt_inkling_scheduling':strategy} if strategy else {})
    cfg.max_concurrent_batches=1 if sy else 2
    cfg.max_in_flight_tokens=16*cfg.max_concurrent_batches
    events=[]
    class Observed(DispatchProbe,LoopScheduler if sy else LoopAsyncScheduler):
        def trace_event(self,event,**z):
            z.pop('configured',None)
            events.append(dict(event=event,**z))
        def _reserve_batch(self,builder,op,candidate,failed):
            sel=super()._reserve_batch(builder,op,candidate,failed)
            if getattr(candidate,'atomic_share',False):
                self.trace_event('share',accepted=bool(sel[0]))
            return sel
        def _preempt_request(self,state):
            self.trace_event("preempt",req=state.request.request_id)
            return super()._preempt_request(state)
    s=Observed(cfg,kv,None,4,None)
    pool=s._kv_cache_manager.block_pool
    free=pool.get_num_free_blocks()
    q=deque()
    todo=deque(sorted(enumerate(scenes[scene]),key=lambda i:i[1][0]))
    reqs={}
    aborted_id=None
    for tick in range(20000):
        while todo and todo[0][1][0]<=tick:
            i,(at,n,k)=todo.popleft()
            rid=f'q{i:02d}'
            r=request(rid, prompt=[111]*n,max_tokens=k, loops=1+i%3 if scene=='mixed' else 3,priority=i%3 if policy=='priority' else 0)
            r.arrival_time=100+at+i*0.001
            if scene=='terminal' and i==1:r.sampling_params.update_from_generation_config({},eos_token_id=42)
            s.add_request(r)
            reqs[rid]=r
        if not s._request_states and not q:
            if not todo:break
            continue
        o=s.schedule()
        if o.spans:
            q.append(o)
            if scene=='terminal' and not aborted_id and any(x.sample and x.request_id=='q00' for x in o.spans):
                s.finish_requests('q00',aborted())
                aborted_id='q00'
        if q and (not o.spans or len(q)>=cfg.max_concurrent_batches):
            complete(s,q.popleft())
    else: raise AssertionError((scene,mode,'did not drain',events[-1]))
    assert all(r.num_output_placeholders==0 for r in reqs.values())
    for rid,r in reqs.items():
        expected=0 if rid==aborted_id else 1 if rid=='q01' and scene=='terminal' else r.max_tokens
        assert list(r.output_token_ids)==[42]*expected,(rid,mode,scene,r.output_token_ids,expected)
    assert free==pool.get_num_free_blocks() and not s._request_states
    v=[e for e in events if e['event']=='dispatch']
    assert not any(e['bad_core'] for e in v)
    wait=Counter(k for e in v if e['rows'] for k in e['waiting'] if k not in e['admitted'])
    row=dict(mode=mode,case=scene,dispatch=dict(Counter(e['op'] for e in v)),
       d_hits=sum(len(e['d_hits']) for e in v),contested=sum(e['rf_contested'] for e in v),
       reordered=sum(e['reordered'] for e in v),shared=sum(e.get('accepted',False) for e in events),
       preemptions=sum(e['event']=='preempt' for e in events),
       restored=sum(info[0]=='PREEMPTED' and k in e['admitted'] for e in v for k,info in e['waiting'].items()),
       max_wait=max(wait.values(),default=0),free=free,completed=len(reqs)-bool(aborted_id),cancelled=int(bool(aborted_id)))
    return json.dumps(events,sort_keys=True,separators=(',',':')),row
rows=[]
for case in scenes:
    for key in [*modes,'sync','priority']:
        a,row=run(key,case)
        b,_=run(key,case)
        assert a==b
        row['sha256']=hashlib.sha256(a.encode()).hexdigest()
        (out/(key+'-'+case+'.json')).write_text(a)
        rows.append(row)
        if key=='explicit-g2':assert row['sha256']==rows[-2]['sha256']
        print(key,case,row['max_wait'],row['d_hits'],row['shared'],row['preemptions'],flush=True)
(out/'summary.json').write_text(json.dumps(rows,indent=1))
