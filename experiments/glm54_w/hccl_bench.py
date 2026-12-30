"""P14 single-node collective latency. No model, vLLM import, or checkpoint tensors."""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path

WARMUP = 5
SAMPLES = 31
OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")


def inputs(torch, op, rank, size, tokens, hidden, device):
    """Full tensor size is tokens x hidden. Shards have tokens / size rows."""
    if op not in OPS or (op != "all_reduce" and tokens % size):
        raise ValueError("invalid collective shape")
    rows = tokens // size if op == "all_gather" else tokens
    out = tokens // size if op == "reduce_scatter" else tokens
    src = torch.full((rows, hidden), rank + 1, device=device, dtype=torch.bfloat16)
    dst = src if op == "all_reduce" else src.new_empty((out, hidden))
    return src, dst


def invoke(dist, op, src, dst):
    if op == "all_reduce":
        dist.all_reduce(src)
    elif op == "all_gather":
        dist.all_gather_into_tensor(dst, src)
    elif op == "reduce_scatter":
        dist.reduce_scatter_tensor(dst, src)
    else:
        dist.all_to_all_single(dst, src)


def check_output(torch, op, dst, size):
    if op in ("all_reduce", "reduce_scatter"):
        return bool((dst == size * (size + 1) // 2).all().item())
    # Every source rank sends its own value to every destination.
    peer = torch.arange(1, size + 1, device=dst.device, dtype=torch.int32).to(dst.dtype)
    return bool((dst.view(size, -1) == peer[:, None]).all().item())


def measure(torch, dist, op, rank, size, tokens, hidden, device, sync):
    src, dst = inputs(torch, op, rank, size, tokens, hidden, device)
    invoke(dist, op, src, dst)
    first = check_output(torch, op, dst, size)
    # Avoid overflow across in-place reductions. Verify nonzero payloads outside timing.
    if op == "all_reduce":
        src.zero_()
    for _ in range(WARMUP):
        invoke(dist, op, src, dst)
    dist.barrier()
    sync()
    samples = []
    for _ in range(SAMPLES):
        start = time.perf_counter_ns()
        invoke(dist, op, src, dst)
        sync()
        samples.append((time.perf_counter_ns() - start) / 1000)
    src.fill_(rank + 1)
    invoke(dist, op, src, dst)
    last = check_output(torch, op, dst, size)
    return dict(checked=first and last, us=samples)


def save(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)


def worker(rank, size, hidden, widths, folder):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group(
        "hccl",
        rank=rank,
        world_size=size,
        init_method=(folder / "rendezvous").as_uri(),
        timeout=timedelta(seconds=120),
    )
    try:
        state = dict(
            rank=rank,
            hidden=hidden,
            mode=os.environ["HCCL_OP_EXPANSION_MODE"],
            mib=int(os.environ["HCCL_BUFFSIZE"]),
            data={},
        )
        for op in OPS:
            for n in widths:
                if op != "all_reduce" and n % size:
                    continue
                state["data"][f"{op}/{n}"] = measure(
                    torch, dist, op, rank, size, n, hidden, device, torch.npu.synchronize
                )
                save(folder / f"rank{rank}.json", state)
                if rank == 0:
                    print("HCCL_POINT", op, n, flush=True)
        state["free_mib"] = int(torch.npu.mem_get_info(device)[0]) // 2**20
        save(folder / f"rank{rank}.json", state)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    import torch.multiprocessing as mp

    folder = Path(os.environ["W_RUN"])
    spec = json.loads((folder / "job.json").read_bytes())
    size = spec["ranks"]
    mp.spawn(worker, args=(size, spec["hidden"], spec["widths"], folder), nprocs=size, join=True)
