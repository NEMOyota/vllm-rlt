"""Diagnostic service only. No hooks are installed by bench.py for timed runs."""
from probe292 import wrap,records,now
import hashlib
active=None
fused=False
def install(R,W,M,C):
    import os
    audit=None
    if os.environ.get('PR292_AUDIT')=='1':
        import audit292 as audit
        audit.sample_hook(wrap)
    if C is not None:
        @wrap(W,'execute_loop_step')
        def fusedstep(fn,self,*a,**k):
            global fused
            fused=True
            try:return fn(self,*a,**k)
            finally:fused=False
        @wrap(C,'matches')
        def match(fn,self,*a,**k):
            ok=fn(self,*a,**k)
            if active is not None:active['matched']=bool(ok)
            return ok
        @wrap(R,'_replay_core')
        def replay(fn,self,*a,**k):
            v=fn(self,*a,**k)
            if active is not None:active['reuse']=True
            return v
    @wrap(R,'_execute_loop_group')
    def run_group(fn,self,step,output,*a,**k):
        global active,runner
        runner=self
        spans=step.spans
        if not spans:return fn(self,step,output,*a,**k)
        n=sum(s.prefill for s in spans)
        tag='route'
        row=dict(kind='pure' if n==len(spans) else 'mixed' if n else 'decode',
                 op=step.op.value,depth=spans[0].depth,rows=len(spans),p=n,t=sum(s.token_count for s in spans),
                 start=now(),tokens=[s.token_count for s in spans],pos=[s.token_start for s in spans],
                 explicit=step.explicit_positions,one=k.get('single_group'),fused=fused,reuse=False,
                 matched=None,graphs=[],prepared=[],attached=False,
                 draft=any(getattr(s,'draft_count',0) for s in spans))
        active=row
        if audit: audit.remember(row)
        try:
            return fn(self,step,output,*a,**k)
        finally:
            row['end']=now()
            row['mode']=str(step.cudagraph_mode_override)
            row['uniform']=step.is_uniform_decode
            b=step.prepared_batch
            if b is not None:
                row['attached']=getattr(b,'replay_frame',None) is not None
                row['desc']=str(b.descriptor.cg_mode)
                row['width']=b.descriptor.num_tokens
                row['attn_inputs']=b.attn_inputs is not None
                row['packed']=b.packed_state is not None
                row['keep']=bool(b.keep_model_state)
                row['ordered']=[s.request_id for s in step.ordered_spans]==[s.request_id for s in spans]
            records[tag].append(row)
            active=None
    @wrap(M,'run')
    def graph(fn,self,variant,step,*a,**k):
        v=fn(self,variant,step,*a,**k)
        if active is not None: active['graphs'].append((k['mode'].name,step.num_tokens_after_padding or active['t'],bool(v[1])))
        if active is not None and audit:audit.capture(runner,active,variant,step,v)
        return v
    for method in ['prepare_inputs','prepare_attn']:
        @wrap(R,method)
        def prep(fn,self,*a,_m=method,**k):
            t=now()
            v=fn(self,*a,**k)
            if active is not None:active['prepared'].append([_m,t,now()])
            return v

