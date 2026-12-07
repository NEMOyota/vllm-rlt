"""CPU-only agreement and MP failure-path witness. No GPU or model collective."""
from multiprocessing.connection import wait
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,multiprocessing as mp,os,sys,time
import torch
from vllm import distributed as vd
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager as Manager
from vllm_rlt.core.loop_types import LoopOp
from vllm.v1.executor.multiproc_executor import WorkerProc

def child(rank,n,ready,release,path,init):
    from datetime import timedelta
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',init_method='file://'+init,world_size=n,rank=rank,timeout=timedelta(seconds=35))
    g=object.__new__(Manager)
    g.config=SimpleNamespace(speculative_config=None,kv_transfer_config=None,lora_config=None,parallel_config=SimpleNamespace(tensor_parallel_size=n,world_size=n,distributed_executor_backend='mp',nnodes=1,prefill_context_parallel_size=1,decode_context_parallel_size=1,data_parallel_size=1,enable_expert_parallel=False,use_ubatching=False))
    result=[]
    with patch.object(vd,'get_tp_group',return_value=SimpleNamespace(cpu_group=torch.distributed.group.WORLD)):
        for case in ('agree','local-backend','different-widths'):
            g.full_decode_sizes=(1,4,8) if case!='different-widths' or rank!=n-1 else (1,3,4,8)
            runner=SimpleNamespace(model_state=SimpleNamespace(supports_tp_decode_padding=lambda *_:case!='local-backend' or rank!=n-1))
            result.append(g._enable_tp_decode_padding(runner,None))
    assert result==[True,False,False]
    torch.distributed.destroy_process_group()
    def fallback(*_):raise AssertionError("unexpected local eager launch")
    state=SimpleNamespace(requires_tp_replay=True,num_tokens_after_padding=4,op=LoopOp.CORE)
    proc=SimpleNamespace(rank=rank,worker=SimpleNamespace(execute_model=lambda:Manager._fallback(state,'simulated view mismatch',fallback,())),handle_output=lambda *_:None)
    Path(path,f'rank{rank}.json').write_text(json.dumps(result))
    ready.wait(25)
    if rank==n-1:WorkerProc._execute_worker_rpc(proc,('execute_model',(),{},0))
    else:release.wait(30)

if __name__=='__main__':
    import tempfile
    n=int(sys.argv[1]);path=Path(sys.argv[2]);path.mkdir(exist_ok=True)
    ctx=mp.get_context('fork');bar=ctx.Barrier(n);release=ctx.Event()
    with tempfile.TemporaryDirectory() as tmp:
        jobs=[ctx.Process(target=child,args=(r,n,bar,release,str(path),tmp+'/init')) for r in range(n)]
        for p in jobs:p.start()
        try:
            start=time.monotonic();dead=wait([p.sentinel for p in jobs],60)
            assert jobs[-1].sentinel in dead,[(p.pid,p.exitcode) for p in jobs]
        finally:
            release.set()
            for p in jobs:
                p.join(10)
                if p.is_alive():p.terminate();p.join(5)
        codes=[p.exitcode for p in jobs]
        assert codes[:-1]==[0]*(n-1) and codes[-1]==1,codes
        print(json.dumps(dict(tp=n,exitcodes=codes,elapsed=time.monotonic()-start,all_rank_votes=[json.loads((path/f'rank{r}.json').read_text()) for r in range(n)])))
