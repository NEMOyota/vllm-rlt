"""Verify HCCL data in both directions before touching any model weights."""

import json
import os
from datetime import timedelta
from pathlib import Path


def probe(torch, dist, device, *, elements=64):
    rank, size = dist.get_rank(), dist.get_world_size()
    if size != 16:
        raise ValueError(f"expected EP16, got {size}")
    value = torch.tensor([rank + 1], dtype=torch.float32, device=device)
    dist.all_reduce(value)
    reduced = value.item()
    # Each source sends a different payload to every destination.
    payload = torch.arange(size, device=device, dtype=torch.int32)
    tx = (payload + rank * size).repeat_interleave(elements)
    rx = torch.empty_like(tx)
    dist.all_to_all_single(rx, tx)
    if reduced != size * (size + 1) // 2 or not torch.equal(
        rx, (payload * size + rank).repeat_interleave(elements)
    ):
        raise RuntimeError(f"collective output mismatch on global rank {rank}")
    print(f"LINK_OK rank={rank}")


def check_fabric(torch, dist, device):
    """A larger EP exchange plus CPU control-plane communication on the same ranks."""
    rank = dist.get_rank()
    report = dict(rank=rank, hccl="FAIL", gloo="NOT_RUN")
    try:
        probe(torch, dist, device)
        probe(torch, dist, device, elements=16 * 1024)  # 64 KiB per destination
        report.update(hccl="PASS", gloo="FAIL")
        group = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
        values = torch.zeros(dist.get_world_size(), dtype=torch.int32, device="cpu")
        values[rank] = 1
        dist.all_reduce(values, group=group)
        if not torch.equal(values, torch.ones_like(values)):
            raise RuntimeError(f"Gloo membership mismatch on rank {rank}")
        report["gloo"] = "PASS"
    except Exception as exc:
        report["error"] = type(exc).__name__
        raise
    finally:
        Path(f"rank-{rank}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        check = check_fabric if os.getenv("P16_CHECK") == "1" else probe
        check(torch, dist, torch.device("npu", local))
    finally:
        dist.destroy_process_group()
