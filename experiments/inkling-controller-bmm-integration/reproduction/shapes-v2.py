"""Stress strided real and generated rows, row moves, and graph input updates."""

import json

import torch
from replay import OUT, RAW, backend

old, new = backend("K3"), backend("K4")
data = torch.load(RAW / "small-s38-r0.pt", weights_only=True, map_location="cpu")
rows = data["taps"]["6/mlpblend.pair0"].cuda()
weights = data["weights"]["down"].cuda()
def bits(x, y):
    return int((x.view(torch.int16) != y.view(torch.int16)).sum())

log = []
for batch in (1, 3):
    weight = (weights[3:4] if batch == 1 else weights[:3]).transpose(1, 2)
    for seed in (257, 258, 259):
        torch.manual_seed(seed)
        buf = torch.randn(batch, 512, 9216, device="cuda", dtype=torch.bfloat16)[:, :, ::2]
        target = buf[:, :1].clone()
        target[0, 0] = rows[seed % 6]
        oracle = old(target, weight)
        for m in list(range(1, 129)) + [129,256,512]:
            x = buf[:, :m]
            pos = (seed * 17) % m
            x[:, pos : pos + 1].copy_(target)
            a, b = old(x, weight), new(x, weight)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                z = new(x, weight)
            graph.replay()
            d1 = bits(a, b)
            d2 = bits(b[:, pos : pos + 1], oracle)
            d3 = bits(b,z)
            x.neg_()
            x[:, m - 1 : m].copy_(target)
            graph.replay()
            bb = old(x, weight)
            d4 = bits(bb,z)
            d5 = bits(z[:, -1:],oracle)
            log.append([batch, seed, m, pos, d1, d2, d3, d4, d5])
        (OUT / "shapes.json").write_text(json.dumps(log))
