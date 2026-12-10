import torch
from replay import RAW, backend

t = torch.load(RAW / "small-s38-r0.pt", map_location="cpu", weights_only=True)
a = t["taps"]["6/mlpblend.pair0"].unsqueeze(0).cuda()
w = t["weights"]["down"][3:4].transpose(1, 2).cuda()
if __name__ == "__main__":
    op = backend("K4")
    op(a, w)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    op(a, w)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
