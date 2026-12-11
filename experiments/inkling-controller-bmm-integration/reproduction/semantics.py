import json
from types import SimpleNamespace
from pathlib import Path
import torch
from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer as Layer, Inkling2MessageController, LOOP_STREAMS, pair_rms_norm, blend_rms_norm
from vllm_rlt.models.inkling2.controller import configure_model_controllers
import bi69655
device=torch.device("cuda",0)
rows=[]
for rank in (0,1):
    weights=torch.load(f"/raw/small-s38-r{rank}.pt",map_location=device,weights_only=True)["weights"]
    layers=[]
    for j in range(12):
        l=Layer.__new__(Layer);torch.nn.Module.__init__(l)
        down,up=weights['down'],weights['up']
        l.register_buffer("controller_down",down,persistent=False)
        l.register_buffer("controller_gain_forget",up,persistent=False)
        l.controllers=torch.nn.ModuleDict({k:Inkling2MessageController(down[i],up[i,:2304],up[i,2304:]) for i,k in enumerate(LOOP_STREAMS)})
        layers.append(l)
    m=SimpleNamespace(loop_core=range(6,18),layers=[None]*6+layers)
    old={k:(id(t),t.data_ptr()) for k,t in l.named_parameters()}
    orig=l.blend
    configure_model_controllers(m,device)
    l.process_weights_after_loading()
    assert old=={k:(id(t),t.data_ptr()) for k,t in l.named_parameters()}
    for n in (1,3):
        streams=slice(3,4) if n==1 else slice(0,3)
        for width in (6,8,129,512):
            torch.manual_seed(247)
            dest=torch.randn(1,width,2304,device=device).expand(n,-1,-1)
            msg=torch.randn(n,width,2304,device=device)
            norm=torch.ones(n,2304,device=device)
            pair=pair_rms_norm(dest,msg)
            for new in (False,True):
                h=(bi69655.bmm_batch_invariant if new else torch.bmm)(pair,down[streams].transpose(1,2))
                gain=torch.bmm(h,up[streams].transpose(1,2),out_dtype=torch.float32)
                target=blend_rms_norm(dest,msg,gain,norm,1e-6)
                y=(l.blend if new else orig)(streams,dest,msg,norm,1e-6)
                assert h.dtype==torch.bfloat16 and gain.dtype==torch.float32 and torch.equal(y.view(torch.int16),target.view(torch.int16))
                rows.append([rank,n,width,new])
Path('/exp/out/semantics.json').write_text(json.dumps(rows))
