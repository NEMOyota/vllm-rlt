"""Verify HCCL data in both directions before touching any model weights."""

import os
from datetime import timedelta


def probe(torch, dist, device):
    rank, size = dist.get_rank(), dist.get_world_size()
    if size != 16:
        raise ValueError(f"expected EP16, got {size}")
    value = torch.tensor([rank + 1], dtype=torch.float32, device=device)
    dist.all_reduce(value)
    reduced = value.item()
    # Each source sends a different payload to every destination.
    payload = torch.arange(size, device=device, dtype=torch.int32)
    tx = (payload + rank * size).repeat_interleave(64)
    rx = torch.empty_like(tx)
    dist.all_to_all_single(rx, tx)
    if reduced != size * (size + 1) // 2 or not torch.equal(
        rx, (payload * size + rank).repeat_interleave(64)
    ):
        raise RuntimeError(f"collective output mismatch on global rank {rank}")
    print(f"LINK_OK rank={rank}")


if __name__ == "__main__":
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        probe(torch, dist, torch.device("npu", local))
    finally:
        dist.destroy_process_group()
