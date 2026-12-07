import os
"""CPU recording of tensor geometry inside capture, never inside a serving step."""
import json,time,os
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import torch
from vllm.distributed import get_tp_group
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

def install():
    warm=LoopCudaGraphManager.warmup
    def warmup(self,runner,layout,*,profile_only=False):
        if profile_only:return warm(self,runner,layout,profile_only=True)
        peer=get_tp_group();records=[];context=[None];self.phaseb_events={}
        profile=os.environ.get("PHASEB_EVENTS")=="1"
        t0=time.monotonic()
        new=self._new_entry
        def intercept(mode,fn,inputs,pad,tokens,*args,**kwargs):
            def measured(*xs,**kw):
                start=len(records);previous=context[0];context[0]=[str(mode),tokens]
                try:return fn(*xs,**kw)
                finally:
                    if not torch.cuda.is_current_stream_capturing():del records[start:]
                    context[0]=previous
            return new(mode,measured,inputs,pad,tokens,*args,**kwargs)
        with ExitStack() as hooks:
            hooks.enter_context(patch.object(self,'_new_entry',intercept))
            def wrap(method,orig):
                def call(x,*args,**kw):
                    if context[0] is not None:
                        from vllm_rlt.worker.loop_execution import loop_execution
                        step=loop_execution.get()
                        if step is not None:
                            key=(*context[0],step.op.value,step.ordered_spans[0].depth)
                            records.append([*key,method,list(x.shape),x.element_size()*x.numel()])
                            if profile and key[0]=='FULL' and torch.cuda.is_current_stream_capturing():
                                a=torch.cuda.Event(enable_timing=True,external=True)
                                b=torch.cuda.Event(enable_timing=True,external=True)
                                self.phaseb_events.setdefault(key,[]).append((a,b))
                                a.record()
                                result=orig(x,*args,**kw)
                                b.record()
                                return result
                    return orig(x,*args,**kw)
                return call
            for name in ('all_reduce','all_gather'):
                hooks.enter_context(patch.object(peer,name,wrap(name,getattr(peer,name))))
            result=warm(self,runner,layout,profile_only=False)
        torch.cuda.synchronize()
        Path(f'{os.environ["QUAL_DATA"]}/capture-time-r{peer.rank_in_group}.json').write_text(json.dumps(time.monotonic()-t0))
        Path(f'{os.environ["QUAL_DATA"]}/capture-bytes-r{peer.rank_in_group}.json').write_text(json.dumps(records))
        return result
    LoopCudaGraphManager.warmup=warmup
