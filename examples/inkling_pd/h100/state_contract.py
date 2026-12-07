"""Round-three diagnostic helpers; raw cache tensors are never modified here."""
import torch


def stream_mask(physical_width, ranges, device):
    if len(ranges) != 4:
        raise ValueError("expected K, V, attention output and MLP output")
    mask = torch.zeros(physical_width, dtype=torch.bool, device=device)
    for offset, width in ranges:
        if offset < 0 or width <= 0 or offset + width > physical_width:
            raise ValueError("stream outside owner view")
        if mask[offset:offset + width].any():
            raise ValueError("overlapping streams")
        mask[offset:offset + width] = True
    return mask


def changed_words(a, b):
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape:
        raise ValueError("BF16 snapshot shape or dtype mismatch")
    return a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)


def compare_state(reference, producer, decoder, owner_ranges=None):
    ref_p = changed_words(reference, producer)
    p_d = changed_words(producer, decoder)
    valid = torch.ones(reference.shape[-1], dtype=torch.bool, device=reference.device)
    if owner_ranges is not None:
        valid = stream_mask(reference.shape[-1], owner_ranges, reference.device)
    return dict(ref_p_effective=int(ref_p[..., valid].sum()),
                ref_p_padding=int(ref_p[..., ~valid].sum()), p_d_full=int(p_d.sum()))


def padding_variant(snapshot, ranges, arm):
    """Make a detached branch of a logical history snapshot, never write a live GPU page."""
    mask = stream_mask(snapshot.shape[-1], ranges, snapshot.device)
    result = snapshot.detach().clone()
    if arm == "zero":
        result[..., ~mask] = 0
    elif arm == "pattern":
        tail = result[..., ~mask]
        i = torch.arange(tail.numel(), device=result.device).reshape(tail.shape)
        result[..., ~mask] = torch.where(i % 2 == 0, 3.25, -1.5).to(result.dtype)
    elif arm != "original":
        raise ValueError(arm)
    return result
