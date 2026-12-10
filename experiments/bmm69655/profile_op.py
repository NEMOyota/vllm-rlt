import json
import sys

import torch
from replay import OUT, RAW, backend

name = sys.argv[1]
op = backend(name)
data = torch.load(RAW / "small-s38-r0.pt", map_location="cpu", weights_only=True)
w = data["weights"]["down"][3:4].transpose(1, 2).cuda()
a = data["taps"]["6/mlpblend.pair0"].unsqueeze(0).cuda()
op(a, w)
torch.cuda.synchronize()
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]
) as p:
    op(a, w)
    torch.cuda.synchronize()
(OUT / f"kernels-{name}.json").write_text(
    json.dumps([i.name for i in p.events() if i.device_type == torch.autograd.DeviceType.CUDA])
)
