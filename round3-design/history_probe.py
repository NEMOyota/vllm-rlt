"""Scoped perturbation for a quiescent, exclusively leased diagnostic cache.

The caller resolves one rank, request, group, layer and block-table generation
and holds the lease through restoration. physical_rows contains only the live
history of that request in (physical block, position in block) coordinates.
"""
from contextlib import contextmanager

import torch

from state_contract import padding_variant, stream_mask


@contextmanager
def history_variant(cache, physical_rows, owned_blocks, ranges, arm, *, control_channel=None):
    if cache.ndim != 4 or cache.dtype != torch.bfloat16:
        raise ValueError("expected [block, head, position, channel] BF16 cache")
    rows = tuple(physical_rows)
    if not rows or len(rows) != len(set(rows)):
        raise ValueError("missing or duplicate history rows")
    for block, pos in rows:
        if block <= 0 or block >= cache.shape[0] or block not in owned_blocks:
            raise ValueError("unowned, null or out-of-bounds block")
        if pos < 0 or pos >= cache.shape[2]:
            raise ValueError("out-of-bounds row")
    valid = stream_mask(cache.shape[-1], ranges, cache.device)
    if arm == "effective_control":
        if control_channel is None or not 0 <= control_channel < len(valid) or not valid[control_channel]:
            raise ValueError("control needs a verified effective channel")
    elif arm not in {"original", "zero", "pattern"}:
        raise ValueError(arm)
    def sync():
        if cache.is_cuda:
            torch.cuda.synchronize(cache.device)

    with torch.no_grad():
        sync()
        # Transpose preserves the real cache strides and storage offset.
        view = cache.transpose(1, 2)
        blocks, positions = (torch.tensor(v, device=cache.device) for v in zip(*rows))
        before = view[blocks, positions].clone()
        if arm == "effective_control":
            change = before.clone()
            col = change[..., control_channel]
            col.copy_(torch.where(col == 4, -4.0, 4.0))
        else:
            change = padding_variant(before, ranges, arm)
        # Index only the selected columns. Other heads/rows may share a backing.
        cols = torch.where(~valid)[0] if arm != "effective_control" else torch.tensor(
            [control_channel], device=cache.device
        )
        target = (blocks[:, None], positions[:, None], slice(None), cols[None, :])
        try:
            if arm != "original":
                view[target] = change[:, :, cols].transpose(1, 2)
            sync()
            yield
        finally:
            # The harness must drain all consumers of this branch before returning.
            sync()
            if arm != "original":
                view[target] = before[:, :, cols].transpose(1, 2)
            sync()
