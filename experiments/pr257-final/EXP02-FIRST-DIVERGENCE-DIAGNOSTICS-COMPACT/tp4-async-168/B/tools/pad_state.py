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
    orig=mgr.run if mgr is not None else None
    arrays={}; geometry=[]; guarded=set()
    def save():
        np.savez_compressed(Path(__import__('os').environ['QUAL_DATA'])/f'{mode}-states-r{rank}.npz',**arrays)
        (Path(__import__('os').environ['QUAL_DATA'])/f'{mode}-slots-r{rank}.json').write_text(json.dumps(geometry))
    hooks.callback(save)
    def record(variant,step,xs,kw,out):
        spans=step.ordered_spans
        if any(s.prefill for s in spans):return out
        for row,s in enumerate(spans):
            match=re.search(r'qual[A-C](\d+)s(\d+)(?:-|$)',s.request_id)
            if not match: continue
            member=int(match[2])
            if member>=int(match[1]):continue
            s=spans[row];op=step.op.value;live=len(spans);depth=s.depth
            if mode=="padRecovery" and s.token_start not in (8,9,16,32,63,64,65,80,94):continue
            requested=match[1]
            key=f'{requested}-{s.token_start}-{op}-{depth}' + (f'-row{member}' if member else '')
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
                indices=b.logits_indices.tolist()
                if sorted(indices)!=list(range(live)):
                    geometry.append(['sampling-index-failed',key,indices])
                geometry.append([key,live,b.num_tokens_after_padding,b.num_reqs,int(b.logits_indices.numel()),b.positions[live:b.num_tokens_after_padding].tolist(),torch.unique(tails).tolist()])
            layers = {'prelude':range(6),'core':range(6,18),'coda':range(18,24)}[op]
            p=variant[3]
            for layer in layers:
                lyr=model.layers[layer]
                name,kv=lyr.attn._pass_cache(p);owner=lyr.conv_states[p];md=get_forward_context().attn_metadata
                def cache(name,cache,group,a,b):
                    slot=int(md[group].slot_mapping[row]);block,col=divmod(slot,cache.shape[2])
                    if slot>=0:tensor(f'layer{layer}.'+name,cache[block,:,col,a:b])
                cache('kv',kv,name,0,2*lyr.attn.head_dim)
                for i,(start,width) in enumerate(owner.stream_ranges):
                    cache(f'conv{i}',owner.kv_cache,owner.prefix,start,start+width)
        return out
    def run(variant,step,fn,*xs,**kw):
        guards=[]
        live=len(step.ordered_spans)
        target=(step.op.value,variant[3],live)
        if mode=='padPadded' and step.num_tokens_after_padding and step.num_tokens_after_padding>live and target not in guarded and not any(s.prefill for s in step.ordered_spans):
            guarded.add(target)
            try:
                md=get_forward_context().attn_metadata
                for layer in range(variant[1],variant[2]):
                    lyr=model.layers[layer]
                    name,kv=lyr.attn._pass_cache(variant[3]);owner=lyr.conv_states[variant[3]]
                    for name,cache in [(name,kv),(owner.prefix,owner.kv_cache)]:
                        slots=md[name].slot_mapping[:live].tolist()
                        pages={s//cache.shape[2] for s in slots if s>=0}
                        for page in (0,cache.shape[0]-1):
                            if page not in pages:guards.append((name,page,cache[page],cache[page].clone()))
            except Exception as exc:geometry.append(['canary-failed',repr(exc)])
        out=orig(variant,step,fn,*xs,**kw)
        if guards:
            import hashlib
            def digest(t):
                return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            geometry.append(['canaries',[[name,page,digest(b),digest(a),int((a.view(torch.uint8)!=b.view(torch.uint8)).sum())] for name,page,a,b in guards]])
        try:record(variant,step,xs,kw,out)
        except Exception as exc:geometry.append(['observation-failed',repr(exc)])
        return out
    if mgr is None:
        wrapper=worker.model_runner.get_model()
        original=wrapper._execute_layers
        def eager(step,layers,depth,stack,blocks,inputs,bank,next_layer,next_depth,positions,scale_tau,plan):
            result=original(step,layers,depth,stack,blocks,inputs,bank,next_layer,next_depth,positions,scale_tau,plan)
            record((None,None,None,depth),step,(stack,inputs,bank,positions),dict(stack_output_blocks=0 if step.op.value=='coda' else result[0]+1),result[1])
            return result
        hooks.enter_context(patch.object(wrapper,'_execute_layers',eager))
    else:
        hooks.enter_context(patch.object(mgr,'run',run))
    sampler=worker.model_runner.sampler
    sampler_type=type(sampler)
    original_sample=sampler_type.__call__
    def sample(self,logits,b,*args,**kw):
        if self is sampler:
            for row,req in enumerate(b.req_ids):
                m=re.search(r'qual[A-C](\d+)s(\d+)(?:-|$)',req)
                if m and int(m[2])<int(m[1]) and row<logits.shape[0]:
                    pos=int(b.num_computed_tokens_np[row])
                    if pos>=32 and (mode!="padRecovery" or pos in (32,63,64,65,80,94)):
                        arrays[f'{m[1]}-{pos}-coda-2'+(f'-row{m[2]}' if int(m[2]) else '')+':logits']=logits[row].detach().float().cpu().numpy().copy()
        return original_sample(self,logits,b,*args,**kw)
    hooks.enter_context(patch.object(sampler_type,'__call__',sample))
