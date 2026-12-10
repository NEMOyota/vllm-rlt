"""Snapshot at the manager entry, outside graph replay, in a disposable worker."""
import json, os, re, time, traceback
from pathlib import Path
import torch
from plugin_probe import Plugin

if os.environ.get("TRACE_LAYER")=="1":
    import ops_trace

class Worker(Plugin):
    def arm_boundary(self):
        from vllm.distributed import get_tp_group
        from vllm.forward_context import get_forward_context
        d=Path('/data'); rank=get_tp_group().rank_in_group
        mgr=self.model_runner._loop_cudagraph_manager
        original=mgr.run; timeline=[]; captured=False
        def run(variant,step,fn,*xs,**kw):
            nonlocal captured
            spans=step.ordered_spans
            if captured or not spans or not all('qualC' in s.request_id for s in spans):
                return original(variant,step,fn,*xs,**kw)
            rows=[[s.request_id,s.token_start,s.token_count,s.depth,s.prefill] for s in spans]
            op=step.op.value
            timeline.append([op,rows,step.num_tokens_after_padding or sum(s.token_count for s in spans)])
            delayed=os.environ.get('DELAY_CONTROLS')=='1'
            if delayed and op=='prelude' and rows[0][1]==61 and len(rows)==5:
                (d/f'add-controls-{rank}').touch()
                for _ in range(1000):
                    if (d/'controls-submitted').exists():break
                    time.sleep(.01)
            if delayed:
                if op!='prelude' or rows[0][1]!=64:return original(variant,step,fn,*xs,**kw)
            elif len(timeline)<286:return original(variant,step,fn,*xs,**kw)
            captured=True
            try:
                payload=dict(timeline=timeline,variant=str(variant),mode=str(kw['mode']),required=step.requires_tp_replay)
                (d/f'timeline-{rank}.json').write_text(json.dumps(payload))
                model=self.model_runner.get_model().model
                fc=get_forward_context();md=fc.attn_metadata
                if os.environ.get('COMMON_STATE')=='1':
                    from common_state import install
                    failure=None
                    try:
                        receipt=install(rank,rows,model,md,xs)
                    except Exception:
                        failure=traceback.format_exc()
                    votes=[None]*4
                    torch.distributed.all_gather_object(votes,failure,group=get_tp_group().cpu_group)
                    if any(votes):
                        raise RuntimeError(str(votes))
                    (d/f'import-{rank}.json').write_text(json.dumps(receipt))
                caches={}; meta={}; owners={}
                for i,l in enumerate(model.layers):
                    for p,owner in enumerate(l.conv_states):
                        name,kv=l.attn._pass_cache(p)
                        for n,t in ((name,kv),(owner.prefix,owner.kv_cache)):
                            if n in owners:continue
                            st=t.untyped_storage(); ptr=st.data_ptr()
                            if ptr not in caches:
                                buf=torch.empty(0,device=t.device,dtype=torch.uint8).set_(st,0,(st.nbytes(),),(1,))
                                caches[ptr]=(f'storage{len(caches)}',buf.cpu())
                            owners[n]=dict(storage=caches[ptr][0],shape=list(t.shape),stride=list(t.stride()),offset=t.storage_offset(),dtype=str(t.dtype))
                            m=md[n]
                            meta[n]={k:(v.cpu() if torch.is_tensor(v) else v) for k,v in vars(m).items() if torch.is_tensor(v) or type(v) in (bool,int,float,type(None)) or type(v).__module__=='numpy'}
                inputs=[v.cpu() if torch.is_tensor(v) else v for v in xs]
                actual=dict(caches=dict(caches.values()),owners=owners,meta=meta,inputs=inputs,rng=torch.cuda.get_rng_state(),rows=rows,stack_input_blocks=kw['stack_input_blocks'])
                if os.environ.get('TRACE_LAYER')=='1':
                    import hashlib
                    weights={}
                    for key,par in model.named_parameters():
                        view=par.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
                        weights[key]=[str(par.dtype),list(par.shape),hashlib.sha256(memoryview(view)).hexdigest()]
                    (d/f'weights-{rank}.json').write_text(json.dumps(weights))
                actual['layer0_weights']={k:t.detach().cpu() for k,t in model.layers[0].attn.named_parameters() if 'weight' in k}
                actual['stream_ranges']=list(model.layers[0].conv_state.stream_ranges)
                actual['padding']=None if fc.is_padding is None else fc.is_padding.cpu()
                actual['batch']=None if step.prepared_batch is None else {
                    key:value.cpu() for key in ('idx_mapping','logits_indices','input_ids','positions','seq_lens','query_start_loc') if torch.is_tensor(value:=getattr(step.prepared_batch.input_batch,key,None))}
                torch.save(actual,d/f'entry-{rank}.pt')
                # Observe the real five rows' persisted state after graph return, before next stage.
                fallback=[]
                def eager(*a,**k):
                    fallback.append(True)
                    return fn(*a,**k)
                out=original(variant,step,eager,*xs,**kw)
                post={}
                after={}
                address_log={}
                for i in range(6):
                    l=model.layers[i];owner=l.conv_states[0]; name,kv=l.attn._pass_cache(0)
                    for n,t in ((name,kv),(owner.prefix,owner.kv_cache)):
                        slots=md[n].slot_mapping[:len(spans)].tolist()
                        post[n]=torch.stack([t[s//t.shape[2],:,s%t.shape[2]].cpu() for s in slots])
                        ptr=t.untyped_storage().data_ptr()
                        if ptr not in after:
                            raw=torch.empty(0,device=t.device,dtype=torch.uint8).set_(t.untyped_storage(),0,(t.untyped_storage().nbytes(),),(1,))
                            after[ptr]=raw.cpu()
                        original_bytes=caches[ptr][1]
                        src=original_bytes.view(t.dtype).as_strided(t.shape,t.stride(),t.storage_offset())
                        scrub=after[ptr].view(t.dtype).as_strided(t.shape,t.stride(),t.storage_offset())
                        ranges=owner.stream_ranges if n==owner.prefix else [(0,2*l.attn.head_dim)]
                        address_log[n]=dict(slots=slots,tail=md[n].slot_mapping[len(spans):].tolist(),ranges=list(ranges),layout=owners[n])
                        for slot in slots:
                            block,col=divmod(slot,t.shape[2])
                            for off,width in ranges:
                                scrub[block,:,col,off:off+width].copy_(src[block,:,col,off:off+width])
                extra={caches[ptr][0]:int((buf!=caches[ptr][1]).sum()) for ptr,buf in after.items()}
                (d/f'isolation-{rank}.json').write_text(json.dumps(dict(outside_real_writes=extra,owners=address_log)))
                taps={} if os.environ.get('TRACE_LAYER')!='1' else {k:v.cpu() for (k,w),v in ops_trace.buffers.items() if w==timeline[-1][-1]}
                torch.save(dict(post=post,fallback=fallback,taps=taps),d/f'post-{rank}.pt')
            except Exception:
                (d/f'error-{rank}.txt').write_text(traceback.format_exc())
            (d/f'end-{rank}').touch()
            # All ranks stop at the same stage; host shuts down this disposable container.
            time.sleep(100)
            raise RuntimeError('end of bounded diagnostic')
        mgr.run=run
        return {"rank":int(rank)}
