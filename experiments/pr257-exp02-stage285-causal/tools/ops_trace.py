"""Capture destination tensors on eager warmup. Graph bodies only enqueue device copies."""
import torch
from vllm.models.inkling2.nvidia.attention import Inkling2Attention as A
from vllm.models.inkling2.nvidia.sconv import Inkling2ShortConv as S
buffers={}
def put(key,t):
    if not torch.is_tensor(t) or t.ndim==0 or t.shape[0] not in (5,8):return
    k=(key,t.shape[0])
    if k not in buffers:
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('missing warmup destination '+key)
        buffers[k]=torch.empty_like(t)
    buffers[k].copy_(t)
def layer0(obj):return '.layers.0.' in obj.prefix
proj=A._project
def project(self,q,k,v):
    out=proj(self,q,k,v)
    if layer0(self):
        for name,t in zip(('norm.q','norm.k','norm.v','proj.q','proj.r','proj.gate','proj.sinks','proj.k','proj.v'),(q,k,v,*out)):put(name,t)
    return out
A._project=project
dec=A._decode_attention
def decode(self,md,kv,q,rel,gate,sinks,output,splits,n):
    if layer0(self):
        put('decode.q',q)
        put('decode.rel.keys0_64',rel[:q.shape[0],:,-128:-63])
        put('decode.gate',gate)
        put('decode.sinks',sinks)
    result=dec(self,md,kv,q,rel,gate,sinks,output,splits,n)
    if layer0(self):put('attention.out',output)
    return result
A._decode_attention=decode
fwd=A.forward
def forward(self,*args,**kw):
    out=fwd(self,*args,**kw)
    if layer0(self):put('o_proj.out',out)
    return out
A.forward=forward
mix=S.conv_mix
def conv(self,x,positions,out,*args,**kw):
    active=layer0(self.owner)
    if active:put(f'conv{self.stream}.reduced',x)
    result=mix(self,x,positions,out,*args,**kw)
    if active:put(f'conv{self.stream}.out',out)
    return result
S.conv_mix=conv
from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel as L
from vllm.models.inkling2.nvidia.moe import Inkling2MoE as M
at_first=False
layer=L._run_layer
def run_layer(self,i,pass_idx,stack,num_blocks,*args,**kw):
    global at_first
    at_first=i==0
    if at_first:put('embedding',stack[num_blocks])
    try:
        n,inputs=layer(self,i,pass_idx,stack,num_blocks,*args,**kw)
        if at_first:put('layer0.residual',stack[n]);put('layer0.next',inputs[0])
        return n,inputs
    finally:at_first=False
L._run_layer=run_layer
mlp=M.forward
def run_mlp(self,x,*args,**kw):
    if at_first:put('mlp.in',x)
    r=mlp(self,x,*args,**kw)
    if at_first:put('mlp.out',r)
    return r
M.forward=run_mlp
