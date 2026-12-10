"""Replay only the recorded layer-zero TP sum. No model, scheduler or plugin execution."""
import json,os,sys
from pathlib import Path
import torch,torch.distributed as dist
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('gloo')
comm=PyNcclCommunicator(dist.group.WORLD,rank);assert not comm.disabled
root=Path(sys.argv[1]);working=Path(sys.argv[2]);data={}
for role,n in zip(('exact5','padded8'),sys.argv[3:5]):
   d=next((root/'runs').glob(f'*/*{n}/data'));data[role]=[torch.load(d/f'post-{i}.pt',map_location='cpu',weights_only=False)['taps'] for i in range(4)]
def compare(x,y):
 d=(x.double()-y.double()).abs()
 return dict(different=int((x!=y).sum()),max_abs=float(d.max()),mean_abs=float(d.mean()))
ref=torch.stack([d['o_proj.out'][:5].double() for d in data['exact5']]).sum(0)
assert all(torch.equal(a['o_proj.out'][:5],b['o_proj.out'][:5]) for a,b in zip(*data.values()))
scores=[]; by={};meta={}
for case,v in [('exact5',data['exact5']),('padded8',data['padded8']),('zero_tail8',data['padded8'])]:
 x=v[rank]['o_proj.out'].contiguous().cuda();y=torch.empty_like(x)
 if case=='zero_tail8':x[5:].zero_()
 assert x.ndim==2 and x.shape[1]==2304
 for mode in ['eager','graph']:
    comm.all_reduce(x,y);torch.cuda.synchronize()
    if mode=='graph':
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):comm.all_reduce(x,y)
    for j in range(3):
        if mode=='graph':graph.replay()
        else:comm.all_reduce(x,y)
        o=y[:5].cpu();by[case,mode,j]=o
        scores.append(dict(case=case,mode=mode,repeat=j,vs_engine=compare(o,v[rank]['conv2.reduced'][:5]),vs_fp64=compare(o,ref),vs_rounded_reference=compare(o,ref.bfloat16())))
for mode in ['eager','graph']:
 meta[mode]=dict(width_difference=compare(by['exact5',mode,0],by['padded8',mode,0]),tail_change=compare(by['padded8',mode,0],by['zero_tail8',mode,0]),stable=all(torch.equal(by[c,mode,0],by[c,mode,j]) for c in data for j in range(3)))
(working/f'collective-{rank}.json').write_text(json.dumps(dict(rank=rank,backend='PyNcclCommunicator',nccl=str(comm.nccl.ncclGetVersion()),summary=meta,observations=scores),indent=2))
dist.destroy_process_group()
