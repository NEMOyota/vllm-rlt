"""Experimental bulk handoff of committed hybrid KV pages between paired TP ranks.

Both hosts construct the same logical ticket through a trusted control plane.
The transport sends tensors only. Callers own the page leases and may publish a
new destination table only after a successful commit on all ranks.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from vllm_rlt.core.pd_handoff import compatible_pages, handoff_key, layout_key

BlockIds = tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class Ticket:
    """Rows through the last committed Coda, excluding the first decode query."""

    request_id: str
    source_engine: str
    generation: int
    model_revision: str
    tokens: tuple[int, ...]
    source_blocks: int
    source_ids: BlockIds

    def key(self) -> str:
        if not all((self.tokens, self.request_id, self.source_engine, self.model_revision)):
            raise ValueError("Incomplete GLM transfer identity")
        if self.generation < 0 or any(
            type(t) is not int or not 0 <= t < 2**32 for t in self.tokens
        ):
            raise ValueError("Invalid activation generation or token IDs")
        identity = handoff_key(
            self.tokens,
            {
                "remote_engine_id": self.source_engine,
                "remote_request_id": self.request_id,
                "remote_registration_generation": self.generation,
                "remote_block_ids": self.source_ids,
                "rlt_num_blocks": self.source_blocks,
            },
        )
        return _digest((identity, self.model_revision))


def _digest(values: object) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class PageSlice:
    cache: torch.Tensor
    ids: tuple[int, ...]
    skip: int
    count: int

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.count, *self.cache.shape[2:])

    def gather(self) -> torch.Tensor:
        """Copy only the live suffix, excluding stale left and right padding."""
        indices = torch.tensor(self.ids, device=self.cache.device, dtype=torch.long)
        rows = self.cache.index_select(0, indices).flatten(0, 1)
        return rows.narrow(0, self.skip, self.count).contiguous()

    def scatter(self, data: torch.Tensor) -> None:
        if tuple(data.shape) != self.shape or data.dtype != self.cache.dtype:
            raise ValueError("Invalid KV payload")
        offset = 0
        for i, page in enumerate(self.ids):
            start = self.skip if i == 0 else 0
            length = min(self.cache.shape[1] - start, self.count - offset)
            self.cache[page, start : start + length].copy_(data[offset : offset + length])
            offset += length


@dataclass(frozen=True, slots=True)
class PagePlan:
    ticket: str
    layout: str
    lease: str
    source: bool
    slices: tuple[PageSlice, ...]

    @property
    def nbytes(self) -> int:
        return sum(
            row.cache[0, 0].numel() * row.count * row.cache.element_size() for row in self.slices
        )


def _validate_ids(ids: BlockIds, capacity: int) -> None:
    flat = [page for group in ids for page in group]
    if any(type(page) is not int or not 0 < page < capacity for page in flat):
        raise ValueError("Transfer pages must be real, in-range blocks")
    if len(set(flat)) != len(flat):
        raise ValueError("Aliased transfer pages")


def plan_pages(
    config: Any,
    ticket: Ticket,
    planes: Mapping[str, tuple[torch.Tensor, ...]],
    *,
    destination_ids: BlockIds | None = None,
    lease_generation: int = 0,
) -> PagePlan:
    """Bind native transferable owners to block-major [page, token, ...] tensors.

    Source and destination may have different capacities and physical page IDs.
    Never send query-local Top-K scratch or any uncommitted page suffix.
    """
    key = ticket.key()
    groups = config.transfer_groups
    total = len(ticket.tokens)
    source = destination_ids is None
    ids = ticket.source_ids if destination_ids is None else destination_ids
    if not groups or len(groups) != len(ids) or len(groups) != len(ticket.source_ids):
        raise ValueError("Mismatched KV groups")
    if (source and config.num_blocks != ticket.source_blocks) or lease_generation < 0:
        raise ValueError("Invalid transfer capacity or lease generation")
    owners = [name for group in groups for name in group.kv_cache_specs]
    if not owners or len(set(owners)) != len(owners) or set(planes) != set(owners):
        raise ValueError("Supply exactly the transferable KV layers")
    rows: list[PageSlice] = []
    layout = []
    local: list[tuple[int, ...]] = []
    remote: list[tuple[int, ...]] = []
    device = None
    for group, here, there in zip(groups, ids, ticket.source_ids, strict=True):
        size = group.block_size
        reach = group.sliding_window_reach
        start = max(0, total - reach) if reach else 0
        if size <= 0 or (reach is not None and reach < 0):
            raise ValueError("Invalid page geometry")
        pages = (total - 1) // size - start // size + 1
        if min(len(here), len(there)) < pages:
            raise ValueError("Missing live KV page")
        live = here[-pages:]
        local.append(live)
        remote.append(there[-pages:])
        for name in group.kv_cache_specs:
            if not planes[name]:
                raise ValueError("Missing KV tensor")
            for cache in planes[name]:
                if (
                    cache.ndim < 2
                    or cache.shape[0] < config.num_blocks
                    or cache.shape[1] != size
                    or cache.numel() == 0
                    or (device is not None and cache.device != device)
                    or cache.layout != torch.strided
                    or cache.is_quantized
                    or not cache.is_contiguous()
                ):
                    raise ValueError(f"Expected block-major cache for {name}")
                device = cache.device
                row = PageSlice(cache, live, start % size, total - start)
                rows.append(row)
                layout.append((name, str(cache.dtype), row.shape))
    _validate_ids(tuple(local), config.num_blocks)
    _validate_ids(tuple(remote), ticket.source_blocks)
    if not compatible_pages(groups, total, local, remote):
        raise ValueError("Incompatible hybrid KV layout")
    signature = _digest((layout_key(config, 2), layout))
    lease = _digest((key, signature, local, lease_generation))
    return PagePlan(key, signature, lease, source, tuple(rows))


@dataclass(frozen=True, slots=True)
class Receipt:
    status: str
    lease: str | None
    wire_bytes: int


@torch.inference_mode()
def exchange(
    plan: PagePlan,
    *,
    previous_lease: str | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Receipt:
    """Collectively stage, vote, then write to unpublished destination pages.

    The first half of the default process group is the prefill TP group. Each
    rank pairs with the same local TP rank in the second half. On transport
    failure the caller must discard destination leases and recreate the group.
    """
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2 or world % 2:
        raise ValueError("Expected equal prefill and decode TP groups")
    degree = world // 2
    device = plan.slices[0].cache.device
    retry = previous_lease is not None
    invalid = plan.source != (rank < degree) or (retry and previous_lease != plan.lease)
    control = [int(invalid), int(retry), *bytes.fromhex(plan.ticket)]
    layout_start = len(control)
    header = torch.tensor([*control, *bytes.fromhex(plan.layout)], device=device, dtype=torch.int32)
    peers = [torch.empty_like(header) for _ in range(world)]
    dist.all_gather(peers, header)
    headers = torch.stack(peers).tolist()
    if any(h[0] or h[1:layout_start] != headers[0][1:layout_start] for h in headers) or any(
        headers[i][layout_start:] != headers[i + degree][layout_start:] for i in range(degree)
    ):
        return Receipt("rejected", None, 0)
    if retry:
        return Receipt("duplicate", plan.lease, 0)

    def veto() -> bool:
        result = torch.tensor(
            [int(bool(cancelled and cancelled()))], device=device, dtype=torch.int32
        )
        dist.all_reduce(result, op=dist.ReduceOp.MAX)
        return bool(result.item())

    if veto():
        return Receipt("cancelled", None, 0)
    pending = []
    for row in plan.slices:
        if plan.source:
            data = row.gather()
            dist.send(data.view(torch.uint8), rank + degree)
        else:
            data = torch.empty(row.shape, dtype=row.cache.dtype, device=device)
            dist.recv(data.view(torch.uint8), rank - degree)
            pending.append((row, data))
    if veto():
        return Receipt("cancelled", None, plan.nbytes)
    for row, data in pending:
        row.scatter(data)
    dist.barrier()
    return Receipt("committed", plan.lease, plan.nbytes)
