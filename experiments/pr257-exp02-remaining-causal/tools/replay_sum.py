import os, sys, json
from pathlib import Path
import torch, torch.distributed as dist
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
comm = PyNcclCommunicator(dist.group.WORLD, rank)
assert not comm.disabled
root = Path(sys.argv[1])
stage, layer, pre, post = sys.argv[2:6]
L = 3
results = []
original = {}
seen = {}


def diff(a, b):
    return dict(
        neq=int((a != b).sum()), max_abs=float((a.double() - b.double()).abs().max())
    )


for role, id in zip(["small", "large", "padded"], sys.argv[6:]):
    p = next(root.glob(f"runs/*/{id}/data/s{stage}-r{rank}.pt"))
    d = torch.load(p, map_location="cpu", weights_only=False)["taps"]
    x = d[f"{layer}/{pre}"].contiguous().cuda()
    ref = d[f"{layer}/{post}"][:L]
    original[role] = x[:L].cpu()
    local = original[role].double()
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    results.append(
        dict(
            role=role,
            rank=rank,
            shape=list(x.shape),
            dtype=str(x.dtype),
            payload_bytes=x.numel() * x.element_size(),
            nccl_version=str(comm.nccl.ncclGetVersion()),
        )
    )
    for mode in ["eager", "graph"]:
        y = torch.empty_like(x)
        comm.all_reduce(x, y)
        torch.cuda.synchronize()
        if mode == "graph":
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                comm.all_reduce(x, y)
        for j in range(3):
            if mode == "graph":
                g.replay()
            else:
                comm.all_reduce(x, y)
            v = y[:L].cpu()
            results.append(
                dict(
                    role=role,
                    mode=mode,
                    rep=j,
                    vs_engine=diff(v, ref),
                    vs_fp64=diff(v, local),
                    vs_rounded=diff(v, local.to(v.dtype)),
                )
            )
            seen[role, mode] = v
for a, b in [("small", "large"), ("small", "padded"), ("large", "padded")]:
    for mode in ("eager", "graph"):
        results.append(
            dict(
                pair=[a, b],
                mode=mode,
                input=diff(original[a], original[b]),
                output=diff(seen[a, mode], seen[b, mode]),
            )
        )
(root / f"export/tp4-sync-100/collective-{rank}.json").write_text(
    json.dumps(results, indent=2)
)
dist.destroy_process_group()
