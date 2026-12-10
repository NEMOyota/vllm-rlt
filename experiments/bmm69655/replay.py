"""Replay saved Stage 38 operands in a process dedicated to one backend."""

import json
import sys
from pathlib import Path

import torch

RAW = Path("/raw")
OUT = Path("/exp/out")
ARMS = ["small", "large", "padded"]


def backend(name):
    if name == "K2-Lt":
        torch.backends.cuda.preferred_blas_library("cublaslt")
        name = "K2"
    if name in ("K1", "K2"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, name == "K1")
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k == (
            name == "K1"
        )
    if name == "K3":
        from vllm.model_executor.determinism.batch_invariant import bmm_batch_invariant

        return bmm_batch_invariant
    if name == "K4":
        from bi69655 import bmm_batch_invariant

        return bmm_batch_invariant
    return torch.bmm


def diff(a, b):
    delta = a.double() - b.double()
    return dict(
        mismatch=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
        n=a.numel(),
        max_abs=delta.abs().max().item(),
        rel_l2=(delta.norm() / b.double().norm().clamp_min(1e-30)).item(),
        rmse=delta.square().mean().sqrt().item(),
        nonfinite=int((~a.isfinite()).sum()),
    )


def run(name):
    op = backend(name)
    records = []
    for rank in (0, 1):
        results = {}
        for arm in ARMS:
            obj = torch.load(RAW / f"{arm}-s38-r{rank}.pt", weights_only=True, map_location="cpu")
            x = obj["taps"]["6/mlpblend.pair0"].unsqueeze(0)
            w = obj["weights"]["down"][3:4].transpose(1, 2)
            if arm == "small":
                rows, weight = x.clone(), w.clone()
            assert torch.equal(x[:, :6], rows) and torch.equal(w, weight)
            ref = (x.double() @ w.double()).bfloat16()
            x, w = x.cuda(), w.cuda()
            for rep in range(3):
                eager = op(x, w)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y = op(x, w)
                g.replay()
                for mode, z in [("eager", eager), ("graph", y)]:
                    z = z.cpu()
                    results[arm, mode, rep] = z
                    records.append(
                        dict(
                            rank=rank,
                            arm=arm,
                            mode=mode,
                            rep=rep,
                            shape=list(z.shape),
                            dtype=str(z.dtype),
                            vs_ref=diff(z, ref),
                        )
                    )
        for mode in ("eager", "graph"):
            for rep in range(3):
                for a, b in [("small", "large"), ("small", "padded"), ("large", "padded")]:
                    records.append(
                        dict(
                            rank=rank,
                            pair=f"{a}/{b}",
                            mode=mode,
                            rep=rep,
                            **diff(results[a, mode, rep][:, :6], results[b, mode, rep][:, :6]),
                        )
                    )
        torch.save(results, OUT / f"{name}-r{rank}.pt")
    (OUT / f"{name}.json").write_text(json.dumps(records))


if __name__ == "__main__":
    run(sys.argv[1])
