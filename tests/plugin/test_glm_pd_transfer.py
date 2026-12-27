"""Page slicing and ticket binding on real strided CPU tensors."""

from dataclasses import replace

import pytest
import torch

from benchmarks.glm_pd_transfer import build, example
from vllm_rlt.models.glm_loop.pd_transfer import plan_pages


@pytest.mark.parametrize("length", [1, 127, 128, 129, 255, 256, 257, 2047, 2048, 2049])
def test_live_rows_and_unwritten_page_edges(length):
    src = build(length, 1, True)
    dst = build(length, 1, False)
    assert src.layout == dst.layout and src.ticket == dst.ticket
    assert src.nbytes == dst.nbytes == 32 * length + 16 * min(128, length)
    for i, (a, b) in enumerate(zip(src.slices, dst.slices, strict=True)):
        start = max(0, length - 128) if i == 3 else 0
        assert len(a.gather()) == length - start
        assert a.skip == b.skip == start % 128
        b.scatter(a.gather())
        for t in range(start, length):
            idx = (t // 128) - (start // 128)
            assert torch.equal(a.cache[a.ids[idx], t % 128], b.cache[b.ids[idx], t % 128])
        assert int((b.cache != -1).sum()) == a.gather().numel()


@pytest.mark.parametrize(
    "case", ["missing", "alias", "zero", "range", "short", "layout", "extra", "empty"]
)
def test_invalid_plan_does_not_write(case):
    cfg, ticket, data, ids = example(129, 0, False)
    if case == "missing":
        del data["indexer"]
    if case == "alias":
        ids = (ids[0], ids[0])
    if case == "zero":
        ids = ((0, 1), ids[1])
    if case == "range":
        ids = ((cfg.num_blocks, 1), ids[1])
    if case == "short":
        ticket = replace(ticket, source_ids=((1,), ticket.source_ids[1]))
    if case == "layout":
        data["window"] = (data["window"][0].transpose(1, 2),)
    if case == "extra":
        data["topk"] = data["window"]
    if case == "empty":
        ticket = replace(ticket, tokens=())
    with pytest.raises(ValueError):
        plan_pages(cfg, ticket, data, destination_ids=ids)
    for tensors in data.values():
        assert all((t == -1).all() for t in tensors)


def test_lease_and_model_revision_separate_retries():
    cfg, ticket, data, dest = example(129, 1, False)
    original = plan_pages(cfg, ticket, data, destination_ids=dest)
    retry = plan_pages(cfg, ticket, data, destination_ids=dest, lease_generation=2)
    assert original.ticket == retry.ticket and original.lease != retry.lease
    for changed in (
        replace(ticket, generation=2),
        replace(ticket, request_id="other"),
        replace(ticket, model_revision="another"),
        replace(ticket, tokens=ticket.tokens[:-1] + (22,)),
    ):
        assert changed.key() != ticket.key()
    with pytest.raises(ValueError, match="payload"):
        original.slices[0].scatter(torch.zeros(1))


def test_window_inactive_pages_can_be_sentinels():
    cfg, ticket, data, _ = example(385, 0, True)
    full, win = ticket.source_ids
    change = replace(ticket, source_ids=(full, (0, 0, *win)))
    plan = plan_pages(cfg, change, data)
    assert plan.slices[-1].ids == win
    assert plan.slices[-1].count == 128
