"""Same-process paired host cost of Phase A and B dispatch, five synthetic decode stages."""
from pathlib import Path
from types import SimpleNamespace as NS
from time import perf_counter_ns
from dataclasses import dataclass
from statistics import median
import gc,json
from vllm_rlt.worker import input_batch as ib
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
from vllm_rlt.core.loop_types import LoopOp
scope=dict(ib.__dict__);exec(Path('phase-a-dispatch.py').read_text(),scope)
a=scope['_pad_graph_inputs'];b=ib.LoopInputBuilder._pad_graph_inputs
@dataclass
class Desc:
    cg_mode:object=None
    num_reqs:int=0
    num_tokens:int=0
    uniform_token_count:int=1
    max_query_len:int=1
g=object.__new__(LoopCudaGraphManager);g.tp_decode_padding=True;g.full_decode_sizes=(1,2,4,8,16,32,64,128)
g.mode=ib.CUDAGraphMode.FULL
gc.disable()
out=[]
for tp in (2,4):
    runner=NS(parallel_config=NS(tensor_parallel_size=tp),_loop_cudagraph_manager=g)
    for n in (3,5,8,9,17,33,64):
        state=NS(num_tokens=n,has_prefill=False);d=Desc(num_reqs=n,num_tokens=n);rows=tuple(range(n))
        stages=[]
        for op,depth in [(LoopOp.PRELUDE,0),(LoopOp.CORE,0),(LoopOp.CORE,1),(LoopOp.CORE,2),(LoopOp.CODA,2)]:
            span=NS(prefill=False,token_count=1,input_token=None,check_exit=False,block_start=None,propose_draft=False,draft_coda=False,depth=depth,last_core=depth==2,verifies_block=False)
            stages.append(NS(spans=(span,)*n,op=op,explicit_positions=False,compact_core=False,merged_core=False))
        for call in (a,b):
            for s in stages:call(None,runner,s,state,d,rows)
        vs={'A':[],'B':[]}
        for trial in range(8):
            for mode,call in ([('A',a),('B',b)] if trial%2==0 else [('B',b),('A',a)]):
                start=perf_counter_ns()
                for repeat in range(700):
                    for s in stages:call(None,runner,s,state,d,rows)
                vs[mode].append((perf_counter_ns()-start)/700/1000)
        out.append(dict(tp=tp,width=n,unit='host microseconds per five dispatch calls',a=vs['A'],b=vs['B'],delta_us=median(y-x for x,y in zip(vs['A'],vs['B']))))
Path('dispatch-cost.json').write_text(json.dumps(out,indent=1))
