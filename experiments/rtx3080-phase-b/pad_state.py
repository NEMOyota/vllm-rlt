"""Observe only the held decode waves. Never enable during timed serving."""
from pathlib import Path
import re
import json
import numpy as np
import torch
from vllm.forward_context import get_forward_context
def install(worker,hooks,mode,rank):
    from unittest.mock import patch
    mgr=worker.model_runner._loop_cudagraph_manager
    model=worker.model_runner.get_model().model
    orig=mgr.run
    arrays={}; geometry=[]
    def save():
        np.savez_compressed(Path('/data')/f'{mode}-states-r{rank}.npz',**arrays)
        (Path('/data')/f'{mode}-slots-r{rank}.json').write_text(json.dumps(geometry))
    hooks.callback(save)
    def record(variant,step,xs,kw,out):
        spans=step.ordered_spans
        if any(s.prefill for s in spans):return out
        rows=[i for i,s in enumerate(spans) if re.search(r'qual[A-C](\d+)s0(?:-|$)',s.request_id)]
        if not rows:return out
        row=rows[0];s=spans[row];op=step.op.value;live=len(spans);depth=s.depth
        requested=re.search(r'qual[A-C](\d+)s0',s.request_id)[1]
        key=f'{requested}-{s.token_start}-{op}-{depth}'
        def tensor(name,x):
            if isinstance(x,torch.Tensor):arrays[key+':'+name]=x.detach().float().cpu().numpy().copy()
        stack,inputs,bank,positions=xs[:4]
        stack=step.graph_stack if step.graph_stack is not None else stack
        tensor('stack',stack[:kw['stack_output_blocks'],row])
        if inputs is not None and inputs.ndim==3:tensor('inputs',inputs[:,row])
        if bank is not None and bank.ndim==3:tensor('bank',bank[:,row])
        if isinstance(out,torch.Tensor) and out.ndim==2:tensor('hidden',out[row])
        if step.prepared_batch is not None:
            b=step.prepared_batch.input_batch
            _,slots=step.prepared_batch.attn_inputs
            tails=slots[...,live:b.num_tokens_after_padding]
            geometry.append([key,live,b.num_tokens_after_padding,b.num_reqs,int(b.logits_indices.numel()),b.positions[live:].tolist(),torch.unique(tails).tolist()])
        lyr=model.layers[{'prelude':5,'core':17,'coda':23}[op]]
        p=variant[3]
        name,kv=lyr.attn._pass_cache(p);owner=lyr.conv_states[p];md=get_forward_context().attn_metadata
        def cache(name,cache,group,a,b):
            slot=int(md[group].slot_mapping[row]);block,col=divmod(slot,cache.shape[2])
            if slot>=0:tensor(name,cache[block,:,col,a:b])
        cache('kv',kv,name,0,2*lyr.attn.head_dim)
        for i,(start,width) in enumerate(owner.stream_ranges):
            cache(f'conv{i}',owner.kv_cache,owner.prefix,start,start+width)
        return out
    def run(variant,step,fn,*xs,**kw):
        guards=[]
        if mode=='padPadded' and step.num_tokens_after_padding:
            try:
                lyr=model.layers[{'prelude':5,'core':17,'coda':23}[step.op.value]]
                name,kv=lyr.attn._pass_cache(variant[3]); owner=lyr.conv_states[variant[3]]
                md=get_forward_context().attn_metadata
                for name,cache in [(name,kv),(owner.prefix,owner.kv_cache)]:
                    slots=md[name].slot_mapping[:len(step.spans)].tolist()
                    pages={s//cache.shape[2] for s in slots if s>=0}
                    for page in [0,cache.shape[0]-1]:
                        if page not in pages:
                            guards.append((name,page,cache[page],cache[page].clone()))
            except Exception as exc:geometry.append(['canary-failed',repr(exc)])
        out=orig(variant,step,fn,*xs,**kw)
        if guards:
            geometry.append(['canaries',[[name,page,torch.equal(a.view(torch.uint8),b.view(torch.uint8))] for name,page,a,b in guards]])
        try:record(variant,step,xs,kw,out)
        except Exception as exc:geometry.append(['observation-failed',repr(exc)])
        return out
    hooks.enter_context(patch.object(mgr,'run',run))
    sampler=worker.model_runner.sampler
    sampler_type=type(sampler)
    original_sample=sampler_type.__call__
    def sample(self,logits,b,*args,**kw):
        if self is sampler:
            for row,req in enumerate(b.req_ids):
                m=re.search(r'qual[A-C](\d+)s0(?:-|$)',req)
                if m and row<logits.shape[0]:
                    pos=int(b.num_computed_tokens_np[row])
                    if pos>=32:
                        arrays[f'{m[1]}-{pos}-coda-2:logits']=logits[row].detach().float().cpu().numpy().copy()
        return original_sample(self,logits,b,*args,**kw)
    hooks.enter_context(patch.object(sampler_type,'__call__',sample))
