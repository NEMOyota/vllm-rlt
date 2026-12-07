"""Native CUDA graph capture inventory, traces pre-warm calls only during capture."""
import json,time,torch
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
original_capture=CudaGraphManager.capture
def capture(self,create_forward_fn,*args,**kwargs):
    peer=get_tp_group();records=[];current=[None];start=time.monotonic()
    def create(desc):
        run=create_forward_fn(desc)
        def call(*aa,**kk):
            current[0]=desc
            try:return run(*aa,**kk)
            finally:current[0]=None
        return call
    def wrap(method,original):
        def call(x,*a,**k):
            desc=current[0]
            if desc is not None and torch.cuda.is_current_stream_capturing():
                records.append([desc.cg_mode.name,desc.num_tokens,'model',-1,method,list(x.shape),x.numel()*x.element_size()])
            return original(x,*a,**k)
        return call
    with ExitStack() as hooks:
        for method in ('all_reduce','all_gather'):
            hooks.enter_context(patch.object(peer,method,wrap(method,getattr(peer,method))))
        result=original_capture(self,create,*args,**kwargs)
    torch.cuda.synchronize()
    out=Path('/data');rank=peer.rank_in_group
    (out/f'capture-time-r{rank}.json').write_text(json.dumps(time.monotonic()-start))
    (out/f'capture-bytes-r{rank}.json').write_text(json.dumps(records))
    return result
CudaGraphManager.capture=capture
