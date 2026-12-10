"""Stress strided real and generated rows, row moves, and graph input updates."""

import json

import torch
from replay import OUT, RAW, backend

old, new = backend("K3"), backend("K4")
data = torch.load(RAW / "small-s38-r0.pt", weights_only=True, map_location="cpu")
rows = data["taps"]["6/mlpblend.pair0"].cuda()
weights = data["weights"]["down"].cuda()
log = []
for batch in (1, 3):
    weight = weights[-batch:].transpose(1, 2)
    for seed in (257, 258, 259):
        torch.manual_seed(seed)
        buf = torch.randn(batch, 128, 9216, device="cuda", dtype=torch.bfloat16)[:, :, ::2]
        target = buf[:, :1].clone()
        target[0, 0] = rows[seed % 6]
        oracle = old(target, weight)
        for m in range(1, 129):
            x = buf[:, :m]
            pos = (seed * 17) % m
            x[:, pos : pos + 1].copy_(target)
            a, b = old(x, weight), new(x, weight)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                z = new(x, weight)
            graph.replay()
            d1 = int((a != b).sum())
            d2 = int((b[:, pos : pos + 1] != oracle).sum())
            d3 = int((b != z).sum())
            x.neg_()
            x[:, m - 1 : m].copy_(target)
            graph.replay()
            bb = old(x, weight)
            d4 = int((bb != z).sum())
            d5 = int((z[:, -1:] != oracle).sum())
            log.append([batch, seed, m, pos, d1, d2, d3, d4, d5])
        (OUT / "shapes.json").write_text(json.dumps(log))
