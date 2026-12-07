"""Force the same recorded token history, retaining the natural sampler decisions and raw logits."""
import json,re
from pathlib import Path
import numpy as np
import torch
from vllm.forward_context import get_forward_context
from unittest.mock import patch
from vllm.distributed import get_tp_group
def history_probe(self,label,history=None):
    rank=get_tp_group().rank_in_group
    if label=='off':
        self._history_hook.stop();self._history_stage.stop()
        p=Path(__import__('os').environ['QUAL_DATA'])
        (p/f'history-{self._history_label}-r{rank}.json').write_text(json.dumps(self._history_rows))
        if rank==0:(p/f'recompute-geometry-{self._history_label}.json').write_text(json.dumps(self._history_geom))
        if self._history_states:np.savez_compressed(p/f'recompute-states-{self._history_label}-r{rank}.npz',**self._history_states)
        if self._history_full:np.savez_compressed(p/f'history-{self._history_label}-r{rank}.npz',**self._history_full)
        return len(self._history_rows)
    sampler=self.model_runner.sampler;cls=type(sampler);old=cls.__call__
    self._history_rows=[];self._history_full={};self._history_label=label
    self._history_states={};self._history_geom=[]
    runner=self.model_runner;mgr=runner._loop_cudagraph_manager
    model=runner.get_model().model;old_stage=mgr.run
    def stage(variant,step,fn,*xs,**kw):
        out=old_stage(variant,step,fn,*xs,**kw);spans=step.ordered_spans
        if rank!=0:return out
        ids=[int(re.search(r's(\d+)(?:-|$)',s.request_id)[1]) for s in spans]
        if any(s.prefill for s in spans):
            self._history_geom.append([step.op.value,spans[0].depth,ids,[[s.token_start,s.token_count] for s in spans],step.num_tokens_after_padding])
            return out
        if 1 not in ids:return out
        j=ids.index(1);span=spans[j];pos=span.token_start
        if pos not in (67,68,69,70,75,76):return out
        op=step.op.value;k=f'{pos}-{op}-{span.depth}'
        def save(name,t):
            if isinstance(t,torch.Tensor) and t.numel():self._history_states[k+':'+name]=t.detach().float().cpu().numpy().copy()
        stack,inputs,bank=xs[:3]
        stack=step.graph_stack if step.graph_stack is not None else stack
        save('stack',stack[:kw['stack_output_blocks'],j])
        if inputs is not None and inputs.ndim==3:save('inputs',inputs[:,j])
        if bank is not None and bank.ndim==3:save('bank',bank[:,j])
        if isinstance(out,torch.Tensor) and out.ndim==2:save('hidden',out[j])
        lyr=model.layers[{'prelude':5,'core':17,'coda':23}[op]];depth=variant[3]
        name,kv=lyr.attn._pass_cache(depth);owner=lyr.conv_states[depth]
        md=get_forward_context().attn_metadata
        def cache(field,t,group,start,end):
            slot=int(md[group].slot_mapping[j])
            if slot>=0:
                block,col=divmod(slot,t.shape[2]);save(field,t[block,:,col,start:end])
        cache('kv',kv,name,0,2*lyr.attn.head_dim)
        for i,(start,width) in enumerate(owner.stream_ranges):cache('conv'+str(i),owner.kv_cache,owner.prefix,start,start+width)
        return out
    self._history_stage=patch.object(mgr,'run',stage);self._history_stage.start()
    def sample(obj,logits,batch,*args,**kwargs):
        if obj is not sampler:return old(obj,logits,batch,*args,**kwargs)
        positions=batch.positions[batch.logits_indices].tolist()
        slots=batch.expanded_idx_mapping.long()
        seeds=obj.sampling_states.seeds.gpu[slots].tolist()
        top=logits.topk(2,dim=-1)
        topids=top.indices.tolist();scores=top.values.float().tolist()
        for row,(req,pos) in enumerate(zip(batch.req_ids,positions)):
            j=int(re.search(r's(\d+)(?:-|$)',req)[1]);idx=pos-63
            if rank==0 and j<3 and idx in (0,3,4,5,6,7,11,12,13,14,15,76,77):
                self._history_full[f'{j}-{idx}']=logits[row].detach().float().cpu().numpy().copy()
        out=old(obj,logits,batch,*args,**kwargs)
        candidates=out.sampled_token_ids[:,0].tolist()
        for row,(req,pos) in enumerate(zip(batch.req_ids,positions)):
            j=int(re.search(r's(\d+)(?:-|$)',req)[1]);idx=pos-63
            if not 0<=idx<len(history[j]):raise ValueError((req,pos,idx))
            self._history_rows.append([j,idx,seeds[row],topids[row],scores[row],candidates[row],batch.num_reqs,batch.num_tokens_after_padding])
            out.sampled_token_ids[row,0]=history[j][idx]
        return out
    self._history_hook=patch.object(cls,'__call__',sample);self._history_hook.start()
    return True
