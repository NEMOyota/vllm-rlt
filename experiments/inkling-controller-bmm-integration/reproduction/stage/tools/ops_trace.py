"""Capture destination tensors on eager warmup. Graph bodies only enqueue device copies."""
import torch
from vllm.models.inkling2.nvidia.attention import Inkling2Attention as A
from vllm.models.inkling2.nvidia.sconv import Inkling2ShortConv as S
buffers={}
markers={}
epoch=None
current=None
def put(key,t):
    if not torch.is_tensor(t) or t.ndim==0 or current is None or t.shape[0] not in (1,2,3,4,5,6,7,8):return
    global epoch
    if epoch is None:epoch=torch.zeros((),device=t.device,dtype=torch.int32)
    k=(current,key,t.shape[0],tuple(t.shape),str(t.dtype))
    if k not in buffers:
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('missing warmup destination '+key)
        buffers[k]=torch.empty_like(t);markers[k]=torch.empty_like(epoch)
    buffers[k].copy_(t);markers[k].copy_(epoch)
def layer0(obj):return True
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
    if active:
        put(f'conv{self.stream}.out',out)
        for j in range(result.shape[0]):put(f'conv{self.stream}.mix{j}',result[j])
    return result
S.conv_mix=conv
from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel as L
from vllm.models.inkling2.nvidia.moe import Inkling2MoE as M
at_first=False
layer=L._run_layer
def run_layer(self,i,pass_idx,stack,num_blocks,*args,**kw):
    global at_first,current
    at_first=True;current=i
    if at_first:put('embedding',stack[num_blocks])
    try:
        n,inputs=layer(self,i,pass_idx,stack,num_blocks,*args,**kw)
        if at_first:put('layer0.residual',stack[n]);put('layer0.next',inputs[0]) if inputs is not None else None
        return n,inputs
    finally:at_first=False;current=None
L._run_layer=run_layer
mlp=M.forward
def run_mlp(self,x,*args,**kw):
    if at_first:put('mlp.in',x)
    r=mlp(self,x,*args,**kw)
    if at_first:put('mlp.out',r)
    return r
M.forward=run_mlp
# Optional expert-local witnesses; unordered/unowned expert slots are masked in analysis.
if __import__('os').getenv('DEEP')=='1':
    from vllm.models.inkling2.nvidia import moe as moe_module
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts
    route=moe_module.select_experts
    ctx={}
    def routed(x,*args,**kwargs):
        result=route(x,*args,**kwargs)
        ids,gamma,order=result
        ctx['width']=len(x);ctx['topk']=ids.shape[1]
        put('router.ids',ids);put('router.weights',gamma.reshape_as(ids))
        return result
    moe_module.select_experts=routed
    gemm=HummingExperts._gemm
    def expert_gemm(self,name,x,rows,alignment,top_k,valid_rows):
        y=gemm(self,name,x,rows,alignment,top_k,valid_rows)
        width=ctx.get('width',0)
        if width and rows==width*ctx['topk']:put('expert.'+name,y.reshape(width,-1))
        return y
    HummingExperts._gemm=expert_gemm
    reduce=moe_module.tensor_model_parallel_all_reduce
    def moe_reduce(x):
        put('pre_moe_sum',x)
        return reduce(x)
    moe_module.tensor_model_parallel_all_reduce=moe_reduce


from torch.utils._python_dispatch import TorchDispatchMode
from vllm_rlt.models.inkling2 import controller as prod
class DownAndUp(TorchDispatchMode):
    def __init__(self,prefix):
        super().__init__()
        self.prefix=prefix
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        y=func(*args,**(kwargs or {}))
        if func in (torch.ops.aten.bmm.default,torch.ops.aten.bmm.dtype):
            kind="down" if y.dtype==torch.bfloat16 else "gain"
            for j,t in enumerate(y):put(f"{self.prefix}.{kind}{j}",t)
        return y
def instrument(model):
    from types import MethodType
    original_down=prod.bmm_batch_invariant
    def down(x,w):
        y=original_down(x,w)
        prefix="attnblend" if x.shape[0]==3 else "mlpblend"
        for j,t in enumerate(y):put(f"{prefix}.down{j}",t)
        return y
    prod.bmm_batch_invariant=down
    for i in model.loop_core:
        l=model.layers[i];orig=l.blend
        def obs(self,streams,dest,msg,norm,eps,_fn=orig):
            prefix="attnblend" if msg.shape[0]==3 else "mlpblend"
            with DownAndUp(prefix):y=_fn(streams,dest,msg,norm,eps)
            for j,t in enumerate(y):put(f"{prefix}.out{j}",t)
            return y
        l.blend=MethodType(obs,l)
