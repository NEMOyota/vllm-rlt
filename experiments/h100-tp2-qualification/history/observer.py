"""Opt-in diagnostics, inactive during unprofiled serving measurements."""
import json
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import torch
from vllm.distributed import get_tp_group
if __import__('os').environ.get('QUAL_COST')=='1':
    from capture_bytes import install
    install()

class Observer:
    from history_probe import history_probe
    def audit(self, label):
        mgr=self.model_runner._loop_cudagraph_manager
        rank=get_tp_group().rank_in_group
        if label=='info':
            return [rank,mgr.tp_decode_padding,mgr.full_decode_sizes]
        if label=='off':
            self._obs.stop()
            if hasattr(self,'_prep'):self._prep.close();del self._prep
            torch.cuda.synchronize()
            for row,start,end in self._events:row['ms']=start.elapsed_time(end)
            (Path(__import__('os').environ['QUAL_DATA'])/f'{self._label}-r{rank}.json').write_text(json.dumps([x[0] for x in self._events]))
            return len(self._events)
        orig=mgr.run
        self._events=[];self._label=label
        self._prep_ms=[]
        if label.startswith('cost'):
            import time
            self._prep=ExitStack()
            self._attn_ms=[]
            def timer(call,log):
                def timed(*args,**kwargs):
                    start=time.perf_counter_ns()
                    val=call(*args,**kwargs)
                    log.append((time.perf_counter_ns()-start)/1e6)
                    return val
                return timed
            runner=self.model_runner
            for obj,name,log in [(runner,'prepare_inputs',self._prep_ms),(runner.model_state,'prepare_attn',self._attn_ms)]:
                self._prep.enter_context(patch.object(obj,name,timer(getattr(obj,name),log)))
        def measured(variant,step,fn,*args,**kw):
            spans=step.ordered_spans
            row=dict(op=step.op.value,depth=spans[0].depth,live=len(spans),physical=step.num_tokens_after_padding or sum(s.token_count for s in spans),required=step.requires_tp_replay,compatible=not (step.explicit_positions or step.compact_core or step.merged_core) and all(not s.prefill and s.token_count==1 and s.input_token is None and not s.check_exit and s.block_start is None and not s.propose_draft and not s.draft_coda and s.depth==spans[0].depth and (step.op.value!='core' or s.last_core==(s.depth==2)) and (step.op.value!='coda' or s.depth==2) for s in spans),prefill=any(s.prefill for s in spans),path='graph',req=[s.request_id for s in spans],pos=[s.token_start for s in spans],variant=str(variant))
            eager_events=[]
            def eager(*a,**k):
                row['path']='eager'
                if not label.startswith('cost') or row['prefill']:return fn(*a,**k)
                def wrap(orig):
                    def call(x,*args,**kw):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        a.record();out=orig(x,*args,**kw);b.record()
                        eager_events.append((a,b,x.numel()*x.element_size()));return out
                    return call
                group=get_tp_group()
                with ExitStack() as hooks:
                    for name in ('all_reduce','all_gather'):
                        hooks.enter_context(patch.object(group,name,wrap(getattr(group,name))))
                    return fn(*a,**k)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            import time
            a.record()
            host=time.perf_counter_ns()
            val=orig(variant,step,eager,*args,**kw);b.record()
            row['host_submit_ms']=(time.perf_counter_ns()-host)*1e-6
            if label.startswith('cost') and not row['prefill']:
                # The diagnostic graph has external CUDA event nodes around each collective.
                b.synchronize()
                row['prepare_host_ms']=self._prep_ms[-1] if self._prep_ms else None
                row['attention_prepare_host_ms']=self._attn_ms[-1] if self._attn_ms else None
                if eager_events:
                    row['collective_ms']=sum(a.elapsed_time(b) for a,b,_ in eager_events)
                    row['collective_count']=len(eager_events)
                    row['eager_bytes']=sum(n for _,_,n in eager_events)
                # FULL coda is captured once at the synthetic depth 0 and serves all terminal depths.
                capture_depth=row['depth'] if row['op']=='core' else 0
                events=getattr(mgr,'phaseb_events',{}).get(('FULL',row['physical'],row['op'],capture_depth),[])
                if row['path']=='graph' and events:
                    row['collective_ms']=sum(start.elapsed_time(end) for start,end in events)
                    row['collective_count']=len(events)
            if label=='slots' and step.prepared_batch is not None and not row['prefill']:
                batch=step.prepared_batch.input_batch
                row['slots']=batch.idx_mapping[:row['live']].tolist()
                maps=step.prepared_batch.attn_inputs[1]
                row['kv0']=maps[0,:row['live']].tolist()
                row['tail']=torch.unique(maps[:,row['live']:row['physical']]).tolist()
                row['logit_rows']=batch.logits_indices.numel()
                row['buffers']=[batch.positions.data_ptr(),maps.data_ptr(),step.graph_stack.data_ptr() if step.graph_stack is not None else None]
            self._events.append((row,a,b))
            return val
        self._obs=patch.object(mgr,'run',measured);self._obs.start()
        return rank

    def rng_capture(self,label):
        rank=get_tp_group().rank_in_group
        if label=='off':
            self._rng_hook.stop()
            (Path(__import__('os').environ['QUAL_DATA'])/f'rng-{self._rng_label}-r{rank}.json').write_text(json.dumps(self._rng))
            return len(self._rng)
        self._rng_label=label;self._rng=[]
        sampler=self.model_runner.sampler;cls=type(sampler);original=cls.__call__
        def measured(obj,logits,batch,*args,**kwargs):
            if obj is sampler:
                mapping=batch.expanded_idx_mapping
                seeds=obj.sampling_states.seeds.gpu[mapping.long()].tolist()
                positions=batch.positions[batch.logits_indices].tolist()
                self._rng.append(dict(ids=list(batch.req_ids),live=batch.num_reqs,
                    physical=batch.num_tokens_after_padding,logit_rows=logits.shape[0],
                    seeds=seeds,positions=positions,slots=mapping.tolist()))
            return original(obj,logits,batch,*args,**kwargs)
        self._rng_hook=patch.object(cls,'__call__',measured);self._rng_hook.start();return True

    def ownership(self,on):
        rank=get_tp_group().rank_in_group
        if not on:
            self._own_hook.stop()
            (Path(__import__('os').environ['QUAL_DATA'])/f'reuse-r{rank}.json').write_text(json.dumps(self._owners))
            return len(self._owners)
        mgr=self.model_runner._loop_cudagraph_manager;original=mgr.run
        seen=set();self._owners=[]
        group=self.model_runner.kv_cache_config.kv_cache_groups[0]
        block=group.block_size
        def record(variant,step,fn,*args,**kwargs):
            out=original(variant,step,fn,*args,**kwargs)
            pb=step.prepared_batch
            if step.op.value=='prelude' and pb and not any(s.prefill for s in step.ordered_spans):
                rows=[(j,s) for j,s in enumerate(step.ordered_spans) if s.request_id not in seen]
                if rows:
                    n=len(step.ordered_spans);batch=pb.input_batch
                    slots=batch.idx_mapping[:n].tolist();maps=pb.attn_inputs[1][0,:n].tolist()
                    for j,s in rows:
                        seen.add(s.request_id);self._owners.append([s.request_id,s.token_start,slots[j],maps[j],block,batch.positions.data_ptr()])
            return out
        self._own_hook=patch.object(mgr,'run',record);self._own_hook.start()
        return True

    def focus(self,mode):
        from focus_trace import switch
        return switch(self,mode)

    def padding(self,on):
        mgr=self.model_runner._loop_cudagraph_manager
        if not hasattr(self,'qualified'):self.qualified=mgr.tp_decode_padding
        if on and not self.qualified:raise RuntimeError('TP padding not qualified')
        mgr.tp_decode_padding=bool(on)
        return [get_tp_group().rank_in_group,mgr.tp_decode_padding,list(mgr.full_decode_sizes)]

    def decode_mask(self,mode):
        mgr=self.model_runner._loop_cudagraph_manager
        if not hasattr(self,'original'):
            self.original=(mgr.full_decode_sizes,mgr.sizes,mgr.entries)
        full,sizes,entries=self.original
        want=full if mode=='dense' else ([1,2,4,8,16,32,64,128] if mode=='narrow' else mode)
        allowed=set(want)&set(full)
        self.model_runner._loop_input_builder.clear_prepared_batch()
        mgr.entries={k:v for k,v in entries.items() if k[0].name!='FULL' or k[2] in allowed}
        mgr.full_decode_sizes=tuple(sorted(allowed))
        mgr.sizes=frozenset(sizes-(set(full)-allowed-set(mgr.prefill_sizes)))
        return [get_tp_group().rank_in_group,list(mgr.full_decode_sizes)]
