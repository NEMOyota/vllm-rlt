import os
import json,time,torch
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu import model_runner as native
st={}
def switch(worker,mode):
    rank=get_tp_group().rank_in_group;r=worker.model_runner
    if mode=='off':
        st['hooks'].close();torch.cuda.synchronize()
        rows=[]
        for ns,end,kind,key,a,b in st['events']:
            rows.append([ns,end,kind,key,st['origin'].elapsed_time(a),a.elapsed_time(b)])
        Path(__import__('os').environ['QUAL_DATA'],f"{st['label']}-rank{rank}.json").write_text(json.dumps(dict(anchor=st['anchor'],rows=rows)))
        st.clear();return rank
    hooks=ExitStack();origin=torch.cuda.Event(enable_timing=True)
    t=time.monotonic_ns();origin.record();origin.synchronize();u=time.monotonic_ns()
    st.update(events=[],hooks=hooks,origin=origin,anchor=[t,u],label=mode[3:])
    active=[None];counter=[0];pr=[None]
    def wrapped(obj,k,identify):
        old=getattr(obj,k)
        def call(*a,**kw):
            key=identify(a,kw)
            e=torch.cuda.Event(enable_timing=True);z=torch.cuda.Event(enable_timing=True);e.record();now=time.monotonic_ns()
            out=old(*a,**kw);end=time.monotonic_ns();z.record()
            st['events'].append((now,end,k,key,e,z))
            return out
        hooks.enter_context(patch.object(obj,k,call))
    orig=r.execute_model
    def outer(v,*a,**kw):
        active[0]=list(v.num_scheduled_tokens.items());counter[0]+=1
        coll=st['label'].startswith('coll')
        sample=(coll and counter[0]==12 or st['label']=='mixed' and counter[0]==45) and not pr[0]
        if sample:
            pr[0]=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]);pr[0].start()
        try:return orig(v,*a,**kw)
        finally:
            if counter[0]==(16 if coll else 48) and pr[0]:
                pr[0].stop();pr[0].export_chrome_trace(f"{os.environ['QUAL_DATA']}/kernels-{st['label']}-r{rank}.json");pr[0]=None
    hooks.enter_context(patch.object(r,'execute_model',outer))
    wrapped(r,'execute_model',lambda a,k:list(a[0].num_scheduled_tokens.items()) if a else [])
    for m in ('update_requests','gather_batch_req_state','_submit_forward'):
        if hasattr(r,m):wrapped(r,m,lambda a,k:active[0])
    mgr=getattr(r,'_loop_cudagraph_manager',None)
    wrapped(r.model_state,'prepare_attn',lambda a,k:active[0])
    if mgr:wrapped(r,'prepare_inputs',lambda a,k:active[0])
    if not hasattr(r,'_loop_cudagraph_manager'):
        model=r.get_model().model;layer=model._run_layer;begins={}
        def visit(i,d,*a,**k):
            name='prelude' if i<6 else ('core'+str(d) if i<18 else 'coda')
            if i in (0,6,18):
                ev=torch.cuda.Event(enable_timing=True);ev.record();begins[name]=(time.monotonic_ns(),ev)
            ret=layer(i,d,*a,**k)
            if i in (5,17,23) and name in begins:
                t,ev=begins.pop(name);end=torch.cuda.Event(enable_timing=True);end.record();st['events'].append((t,time.monotonic_ns(),'layers-'+name,active[0],ev,end))
            return ret
        hooks.enter_context(patch.object(model,'_run_layer',visit))
    if hasattr(r,'sample_tokens'):
        wrapped(r,'sample_tokens',lambda a,k:active[0])
    if st['label']=='mixed' and getattr(getattr(r,'model_config',None),'enforce_eager',False):
        layer_context=[-1,-1]
        model=r.get_model().model
        layer_fn=model._run_layer
        def layer_with_context(i,d,*args,**kwargs):
            layer_context[:]=[i,d]
            try:return layer_fn(i,d,*args,**kwargs)
            finally:layer_context[:]=[-1,-1]
        hooks.enter_context(patch.object(model,'_run_layer',layer_with_context))
        def comm_meta(a,kw):
            x=a[0] if a else next(t for t in kw.values() if isinstance(t,torch.Tensor))
            return [counter[0],*layer_context,x.numel()*x.element_size(),list(x.shape),active[0]]
        for method in ('all_reduce','all_gather'):
            wrapped(get_tp_group(),method,comm_meta)
    if mgr:
        old=mgr.run
        def run(variant,step,fn,*args,**kw):
            key=[step.op.value,[[s.request_id,s.token_start,s.token_count,s.depth,s.prefill] for s in step.ordered_spans],step.num_tokens_after_padding,kw['mode'].name,'graph']
            def fallback(*a,**k):key[-1]='eager';return fn(*a,**k)
            e=torch.cuda.Event(enable_timing=True);z=torch.cuda.Event(enable_timing=True);e.record();t=time.monotonic_ns()
            out=old(variant,step,fallback,*args,**kw);u=time.monotonic_ns();z.record();st['events'].append((t,u,'stage',key,e,z));return out
        hooks.enter_context(patch.object(mgr,'run',run))
    elif not hasattr(r,'_loop_cudagraph_manager'):
        func=native.dispatch_cg_and_sync_dp
        def dispatch(*a,**kw):
            out=func(*a,**kw);desc=out[0];st['desc']=[str(desc.cg_mode) if hasattr(desc,'cg_mode') else str(desc),str(desc.num_tokens)];return out
        hooks.enter_context(patch.object(native,'dispatch_cg_and_sync_dp',dispatch))
        wrapped(r,'prepare_inputs',lambda a,k:[active[0],st.get('desc')])
    if mode.startswith('on-pad'):
        from pad_state import install
        install(worker,hooks,mode[3:],rank)
    return rank
