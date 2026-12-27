"""Independent state audit for ordinary and installed chunk inputs.
Copy only boundary rows of each physical query, and logits for sampled rows.
Keep the logical indices separate from page slots and compare only matched layouts.
"""
import hashlib, re
import torch
from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu.sample.sampler import Sampler

def sha(t):
    x=t.detach().contiguous().cpu()
    return [str(x.dtype),list(x.shape),bool(torch.isfinite(x).all()),hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()]

def req(s):
    ids=re.findall(r'r([0-9]{3})',s)
    return int(ids[0]) if ids else s

last=None
def sample_hook(wrap):
    @wrap(Sampler,'__call__')
    def sample(fn,self,logits,input_batch,*a,**kw):
        if last is not None and last['op']=='coda' and any('p292' in x for x in input_batch.req_ids):
            last['logit_ids']=[req(x) for x in input_batch.req_ids]
            last['logit_hashes']=[sha(x) for x in logits]
        return fn(self,logits,input_batch,*a,**kw)

def remember(rec):
    global last
    last=rec

def capture(runner,rec,variant,step,v):
    if rec['kind']=='decode':return
    ordered=step.ordered_spans
    if not ordered: return
    rec['geom']=[[req(s.request_id),s.token_start,s.token_count,int(s.prefill),s.chunk_id] for s in ordered]
    live=sum(s.token_count for s in ordered)
    assert live==rec['t']
    ctx=get_forward_context()
    b=step.prepared_batch
    if b is None:return
    rec['positions']=sha(b.input_batch.positions[:live])
    rows=[]
    off=0
    for s in ordered:
        rows.append(off)
        off+=s.token_count
        if s.token_count>1:rows.append(off-1)
    out=v[0]
    rec['sampled_rows']=rows
    if isinstance(out,torch.Tensor):
        rec['hidden']=sha(out[rows] if out.ndim==2 else out[:,rows])
    rec['states']={}
    for gi in range(variant[1],variant[2]):
        lyr=runner.get_model().model.layers[gi];depth=variant[3]
        key,kv=lyr.attn._pass_cache(depth)
        conv=lyr.conv_states[depth]
        for kind,owner,cache in [('attn',key,kv),('conv',conv.prefix,conv.kv_cache)]:
            slots=ctx.attn_metadata[owner].slot_mapping[rows].long()
            valid=slots>=0
            slots=slots[valid]
            val=cache[slots//cache.shape[2],:,slots%cache.shape[2]]
            t=val[...,:2*lyr.attn.head_dim] if kind=='attn' else torch.cat([val[...,off:off+w] for off,w in conv.stream_ranges],-1)
            rec['states'][f'{gi}/{depth}/{kind}']={'value':sha(t),'mask':valid.tolist(),'slots':slots.tolist()}

