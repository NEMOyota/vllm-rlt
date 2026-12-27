"""Weight-free, rank-paired GLM KV transport over Gloo or HCCL."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist

from vllm_rlt.models.glm_loop.pd_transfer import Ticket, exchange, plan_pages


def example(length, lane, source, device="cpu", block=128, window=128):
    if min(block, window, length) < 1:
        raise ValueError("Expected positive page, window and token lengths")
    total = (length + block - 1) // block
    nwin = total - max(0, length - window) // block
    owners = (("full", "indexer"), ("window",))
    groups = [
        NS(
            block_size=block,
            sliding_window_reach=reach,
            kv_cache_specs={name: "synthetic" for name in names},
        )
        for names, reach in zip(owners, (None, window), strict=True)
    ]
    source_ids = (tuple(range(1, total + 1)), tuple(range(total + 1, total + 1 + nwin)))
    capacity = total + nwin + 1
    dest_ids = tuple(tuple(capacity + 1 - i for i in group) for group in source_ids)
    ticket = Ticket(
        "probe", "prefill", 1, "synthetic-v1", tuple(range(length)), capacity, source_ids
    )
    config = NS(
        transfer_groups=groups,
        kv_cache_layout="block-major",
        num_blocks=capacity if source else capacity + 2,
    )
    layer_shapes = {
        "full": ((torch.int8, 16), (torch.float16, 4)),
        "indexer": ((torch.int8, 8),),
        "window": ((torch.bfloat16, 8),),
    }
    cache = {}
    for name, shapes in layer_shapes.items():
        tensors = []
        for dtype, width in shapes:
            t = torch.full((config.num_blocks, block, width), -1, device=device, dtype=dtype)
            if source:
                linear = torch.arange(t.numel(), device=device, dtype=torch.int32).view(t.shape)
                t.copy_((linear + lane * 17 + len(tensors) + len(cache)) % 113)
            tensors.append(t)
        cache[name] = tuple(tensors)
    return config, ticket, cache, None if source else dest_ids


def build(length, lane, source, device="cpu"):
    cfg, ticket, cache, dest = example(length, lane, source, device)
    return plan_pages(cfg, ticket, cache, destination_ids=dest)


def _unchanged(plan):
    if not plan.source:
        for row in plan.slices:
            if not (row.cache == -1).all().item():
                raise AssertionError("Unpublished cache rows were changed")


def exercise(length, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    degree = world // 2
    source = rank < degree
    plan = build(length, rank % degree, source, device)
    # A single mismatched producer/consumer must reject the entire transaction.
    wrong = replace(plan, layout="0" * len(plan.layout)) if rank == world - 1 else plan
    if exchange(wrong).status != "rejected":
        raise AssertionError("Mismatched layouts accepted")
    early = exchange(plan, cancelled=lambda: rank == 0)
    if early.status != "cancelled" or early.wire_bytes:
        raise AssertionError("Early cancellation was not collective")
    votes = iter((False, rank == world - 1))
    late = exchange(plan, cancelled=lambda: next(votes))
    if late.status != "cancelled" or late.wire_bytes != plan.nbytes:
        raise AssertionError("Late cancellation was not collective")
    _unchanged(plan)
    dist.barrier()
    start = time.perf_counter()
    receipt = exchange(plan)
    if device != "cpu":
        torch.npu.synchronize()
    elapsed = time.perf_counter() - start
    if receipt.status != "committed":
        raise AssertionError(receipt.status)
    retry = exchange(plan, previous_lease=receipt.lease)
    if retry.status != "duplicate" or retry.wire_bytes:
        raise AssertionError("Retry was not idempotent")
    stale = exchange(plan, previous_lease="expired" if rank == 0 else receipt.lease)
    if stale.status != "rejected":
        raise AssertionError("Stale lease was not rejected")
    if not source:
        src = build(length, rank % degree, True, device)
        for sent, received in zip(src.slices, plan.slices, strict=True):
            torch.testing.assert_close(received.gather(), sent.gather(), rtol=0, atol=0)
            written = (received.cache != -1).sum().item()
            if written != sent.gather().numel():
                raise AssertionError("Out-of-window page write")
    timing = torch.tensor([elapsed], device=device)
    dist.all_reduce(timing, op=dist.ReduceOp.MAX)
    return {
        "tokens": length,
        "pairs": degree,
        "bytes_per_pair": plan.nbytes,
        "commit_ms": round(timing.item() * 1000, 3),
        "cancel": "PASS",
        "retry": "PASS",
        "mismatch": "PASS",
        "rows": "PASS",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    ap.add_argument("--tokens", nargs="+", type=int, default=[127, 128, 129, 2047, 2048, 2049])
    args = ap.parse_args()
    device = "cpu"
    if args.backend == "hccl":
        import torch_npu  # noqa: F401

        device = f"npu:{int(os.environ['LOCAL_RANK'])}"
        torch.npu.set_device(device)
    dist.init_process_group(backend=args.backend, timeout=timedelta(minutes=3))
    try:
        if dist.get_world_size() < 2 or dist.get_world_size() % 2:
            raise ValueError("Use an even world size with paired ranks")
        for length in args.tokens:
            report = exercise(length, device)
            if not dist.get_rank():
                print(
                    json.dumps({"scope": "synthetic_kv", "backend": args.backend, **report}),
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
