"""Record the actual order of physical rows separately from token sampling."""
import re,json
def install(M,R,Sampler,wrap,capture,folder):
    import torch
    pattern=re.compile(r'p292(?:fork|fixed)\d+r\d+')
    selected=None
    def relevant(ids):
        nonlocal selected
        if selected is None:
            path=folder/'targets.json'
            if not path.exists():return False
            selected=json.loads(path.read_text())
        return any((m:=pattern.search(s)) and m.group() in selected for s in ids)
    from probe292 import records
    current=None
    if hasattr(R,'_replay_core'):
        @wrap(R,'_replay_core')
        def reuse(fn,self,*a,**kw):
            result=fn(self,*a,**kw)
            if current is not None:current['reuse']=True
            return result
    @wrap(R,'prepare_inputs')
    def prepare(fn,self,*a,**kw):
        if current is not None:current['inputs']+=1
        return fn(self,*a,**kw)
    @wrap(R,'_execute_loop_group')
    def group(fn,self,step,*a,**kw):
        nonlocal current
        if not step.spans or 'p292queued' not in step.spans[0].request_id:return fn(self,step,*a,**kw)
        current=dict(reuse=False,inputs=0,op=step.op.value,depth=step.spans[0].depth)
        try:
            result=fn(self,step,*a,**kw)
            current['rows']=[(int(re.search('queued[0-9]+r([0-9]+)',s.request_id)[1]),s.token_start,s.token_count,int(s.prefill)) for s in step.ordered_spans]
            current['width']=step.num_tokens_after_padding or sum(x[2] for x in current['rows'])
            records['queued'].append(current)
            return result
        finally:current=None
    @wrap(M,'run')
    def graph(fn,self,variant,step,*a,**kw):
        out=fn(self,variant,step,*a,**kw)
        rows=step.ordered_spans
        if not rows or not relevant(s.request_id for s in rows):return out
        rank=torch.distributed.get_rank()
        live=sum(s.token_count for s in rows)
        batch=step.prepared_batch.input_batch
        rec=dict(rank=rank,op=step.op.value,depth=rows[0].depth,
           order=[(m.group() if (m:=pattern.search(s.request_id)) else 'other',s.token_start,s.token_count,int(s.prefill),int(s.sample)) for s in rows],
           mode=kw['mode'].name,hit=bool(out[1]),width=step.num_tokens_after_padding or live,
           slots=[int(x) for x in batch.idx_mapping_np[:len(rows)]])
        with (folder/f'geometry-{rank}.jsonl').open('a') as f:f.write(json.dumps(rec,default=int,separators=(',',':'))+'\n')
        return out
    @wrap(Sampler,'__call__')
    def sample(fn,self,logits,input_batch,*a,**kw):
        if relevant(input_batch.req_ids):capture(logits,input_batch)
        return fn(self,logits,input_batch,*a,**kw)

