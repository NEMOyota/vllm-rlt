"""Loaded only in diagnostic services. All wrappers call the untouched implementation once."""
import json, os, time, functools, re, hashlib
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import nullcontext
events=defaultdict(list)
records=defaultdict(list)
active=None
latest=None
installed=False
now=time.time_ns
traced=('p292count','p292ops','p292proof')
armed=('p292trip',)
def trace_id(s):
    return next((n[4:] for n in traced+armed if n in s),None)
def trace_step(x,s):
    return [x.op.value,s.token_start,s.token_count,s.depth,s.prefill,s.sample]
def only(x):
    v=getattr(x,'spans',())
    return v[0] if len(v)==1 and trace_id(v[0].request_id) else None
def save(name,x):
    with (folder/name).open('x') as f:json.dump(x,f,separators=(',',':'),default=str)
def mark(rid,kind,start,**info):
    events[rid].append([kind,start,now(),time.monotonic_ns(),info])
def wrap(cls,fn):
    def install(f):
        orig=getattr(cls,fn)
        @functools.wraps(orig)
        def call(self,*args,**kw):return f(orig,self,*args,**kw)
        setattr(cls,fn,call)
        return f
    return install

def register():
    global installed,folder
    if installed:return
    folder=Path(os.environ['PR292_DIR'])
    arm=os.environ['PR292_ARM']
    import torch
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler as S
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor as MP
    from vllm_rlt.worker.gpu_worker import LoopWorker as W
    from vllm_rlt.worker.model_runner import LoopModelRunner as R
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager as M
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    if arm=='B':
        from vllm_rlt.worker.multiproc_executor import LoopMultiprocExecutor as E
        from vllm_rlt.worker.core_replay import CoreReplayController
    else:E=MP
    installed=True
    if os.environ.get('PR292_ROUTE')=='1':
        from route292 import install
        install(R,W,M,CoreReplayController if arm=='B' else None)
        return
    if os.environ.get('PR292_LOGITS')=='1':
        from logit_probe import install
        install(M, R, Sampler, wrap, capture, folder)
        return
    if os.environ.get('PR292_FAIL')=='1':
        @wrap(W,'execute_model')
        def fail(fn,self,scheduler_output,*a,**kw):
            s=only(scheduler_output)
            result=fn(self,scheduler_output,*a,**kw)
            if self.rank==1 and s and trace_id(s.request_id)=='trip' and 'core' in str(scheduler_output.op).lower():
                save("injected.json",dict(when=now(),rank=self.rank,pid=os.getpid(),step=trace_step(scheduler_output,s)))
                raise RuntimeError('PR292 deliberate failure after rank 1 forward')
            return result
        @wrap(W,'execute_loop_step')
        def caught(fn,self,scheduler_output,*a,**kw):
            try:return fn(self,scheduler_output,*a,**kw)
            except SystemExit as exc:
                save(f'system-exit-{self.rank}.json',dict(when=now(),pid=os.getpid(),rank=self.rank,code=str(exc.code)))
                raise
        return
    @wrap(S,'schedule')
    def schedule(fn,self,*a,**kw):
        t=now()
        x=fn(self,*a,**kw)
        s=only(x)
        if s:
            r=self._request_states[s.request_id].request
            mark(s.request_id,'schedule',t,step=trace_step(x,s),pending=r.num_output_placeholders,committed=r.num_output_tokens)
        return x
    @wrap(S,'_commit_tokens')
    def tokens(fn,self,request,tokens,*a,**kw):
        t=now()
        x=fn(self,request,tokens,*a,**kw)
        if trace_id(request.request_id):
            mark(request.request_id,'commit',t,count=request.num_output_tokens,finished=request.is_finished())
        return x
    @wrap(S,'update_from_output')
    def update(fn,self,scheduler_output,model_runner_output,*a,**kw):
        t=now();s=only(scheduler_output)
        x=fn(self,scheduler_output,model_runner_output,*a,**kw)
        if s:
            rid=s.request_id
            last=bool(events[rid] and events[rid][-1][0]=='commit' and events[rid][-1][-1]['finished'])
            mark(rid,'consume',t,step=trace_step(scheduler_output,s))
            if last:
                save(f'clock-{trace_id(rid)}.json',dict(pid=os.getpid(),rid=rid,events=events.pop(rid)))
        return x
    @wrap(E,'execute_model')
    def submit(fn,self,scheduler_output,*a,**kw):
        s=only(scheduler_output)
        self._pr292rid=None if s is None else s.request_id
        self._pr292step=None if s is None else trace_step(scheduler_output,s)
        t=now()
        result=fn(self,scheduler_output,*a,**kw)
        if s: mark(s.request_id,'submit',t,step=self._pr292step,executor=type(self).__name__)
        return result
    @wrap(MP,'collective_rpc')
    def rpc(fn,self,method,*a,**kw):
        rid=getattr(self,'_pr292rid',None)
        t=now()
        x=fn(self,method,*a,**kw)
        if rid and method in ('execute_model','sample_tokens','execute_loop_step'):
            mark(rid,'rpc',t,method=method,step=self._pr292step,reply=kw.get('unique_reply_rank'),executor=type(self).__name__)
        return x
    @wrap(W,'execute_model')
    def forward(fn,self,scheduler_output,*a,**kw):
        global active,latest
        s=only(scheduler_output)
        if not s:return fn(self,scheduler_output,*a,**kw)
        rid=s.request_id;tag=trace_id(rid)
        step=trace_step(scheduler_output,s)
        rec=dict(tag=tag,step=step,rank=self.rank,pid=os.getpid(),graphs=[],prep=[],match=[],reuse=False,
                 fused=bool(getattr(self,'_pr292fused',False)),start=now())
        marker='/'.join(map(str,['pr292',self.rank,*step[:4],int(s.prefill),rec['start']]))
        active=latest=rec
        try:
            with (torch.profiler.record_function(marker) if tag=='ops' else nullcontext()):
                value=fn(self,scheduler_output,*a,**kw)
        finally:
            rec['end']=now()
            records[tag].append(rec)
            active=None
        return value
    if arm=='B':
        @wrap(W,'execute_loop_step')
        def fused(fn,self,*a,**kw):
            self._pr292fused=True
            try:return fn(self,*a,**kw)
            finally:self._pr292fused=False
        @wrap(CoreReplayController,'matches')
        def matches(fn,self,*a,**kw):
            z=fn(self,*a,**kw)
            if active is not None:active['match'].append(bool(z))
            return z
        @wrap(R,'_replay_core')
        def replay(fn,self,*a,**kw):
            z=fn(self,*a,**kw)
            if active is not None:active['reuse']=True
            return z
    for name in ('prepare_inputs','prepare_attn'):
        @wrap(R,name)
        def prep(fn,self,*a,_name=name,**kw):
            t=now()
            z=fn(self,*a,**kw)
            if active is not None:active['prep'].append([_name,t,now()])
            return z
    def tensor(t):
        x=t.detach().contiguous().cpu()
        return dict(shape=list(x.shape),dtype=str(x.dtype),device=str(t.device),
                    finite=bool(torch.isfinite(x).all().item()),sha=hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest())
    @wrap(R,'_execute_loop_group')
    def group(fn,self,*a,**kw):
        global runner
        runner=self
        return fn(self,*a,**kw)
    @wrap(M,'run')
    def run(fn,self,variant,step,*xs,**kw):
        result=fn(self,variant,step,*xs,**kw)
        if active is None:return result
        active['graphs'].append([kw['mode'].name,step.num_tokens_after_padding,bool(result[1])])
        if active['tag']=='proof' and active['step'][1] in (0,128,191,254):
            ctx=get_forward_context()
            batch=step.prepared_batch.input_batch
            live=active['step'][2]
            active.update(slots=batch.idx_mapping[:1].tolist(),positions=batch.positions[:live].tolist())
            out=result[0]
            if isinstance(out,torch.Tensor):
                active['hidden']=tensor(out[:live] if out.ndim==2 else out[:,:live])
            active['states']={}
            for gi in range(variant[1],variant[2]):
                lyr=runner.get_model().model.layers[gi];depth=variant[3]
                key,kv=lyr.attn._pass_cache(depth)
                conv=lyr.conv_states[depth]
                for kind,owner,cache in [('attn',key,kv),('conv',conv.prefix,conv.kv_cache)]:
                    slots=ctx.attn_metadata[owner].slot_mapping[:live].long()
                    assert bool((slots>=0).all())
                    v=cache[slots//cache.shape[2],:,slots%cache.shape[2]]
                    t=v[...,:2*lyr.attn.head_dim] if kind=='attn' else torch.cat([v[...,off:off+w] for off,w in conv.stream_ranges],-1)
                    active['states'][f'{gi}/{depth}/{kind}']=dict(**tensor(t),slots=slots.tolist(),owner=owner)
        return result
    @wrap(R,'sample')
    def sample(fn,self,hidden_states,input_batch,*a,**kw):
        if latest is not None and 'p292proof' in input_batch.req_ids[0]:
            latest['sample_hidden']=tensor(hidden_states[-1:])
        return fn(self,hidden_states,input_batch,*a,**kw)
    @wrap(Sampler,'__call__')
    def sample_logits(fn,self,logits,input_batch,*a,**kw):
        if latest is not None and 'p292proof' in input_batch.req_ids[0]:
            latest['logits']=tensor(logits[0])
        elif any('p292fixed' in rid or 'p292fork' in rid for rid in input_batch.req_ids):
            capture(logits,input_batch)
        return fn(self,logits,input_batch,*a,**kw)

targets=None
def capture(logits,batch):
    import torch, numpy as np
    global targets
    if targets is None:
        targets=json.loads((folder/'targets.json').read_text())
    rank=torch.distributed.get_rank()
    pos=batch.positions[batch.logits_indices].tolist()
    for i,rid in enumerate(batch.req_ids):
        m=re.search(r'p292(?:fork|fixed)\d+r\d+',rid)
        if not m:continue
        tag=m.group(); expected=targets.get(tag)
        if expected is None or pos[i]!=expected: continue
        name=f'{tag}-{rank}'
        p=folder/'logits'/name
        vec=logits[i].detach().float().cpu().numpy()
        with p.with_suffix('.npy').open('xb') as f:np.save(f,vec,allow_pickle=False)
        save(f'logits/{name}.json',dict(request_id=rid,index=i,position=pos[i],rank=rank,
              dtype=str(logits.dtype),shape=list(logits.shape),batch_ids=list(batch.req_ids),
              positions=pos,live=batch.num_tokens,width=batch.num_tokens_after_padding,
              finite=bool(np.isfinite(vec).all()),slot=int(batch.idx_mapping_np[i])))
