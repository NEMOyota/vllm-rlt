"""Check independent attention banks, failure cleanup and shared expert dispatch."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from benchmarks.glm_core_pair import check, example
from vllm_rlt.models.glm_loop.core_pair import run_core_pair


@pytest.mark.parametrize("sizes", [(1, 1), (3, 5), (16, 2), (13, 19)])
def test_shared_mlp_separate_banks(sizes):
    report = check(sizes=sizes)
    assert report["checked_anchors"] == 7
    assert (report["separate_calls"], report["paired_calls"]) == (56, 28)


@pytest.mark.parametrize("bad", ["alias", "depth", "unshared", "capacity", "sp", "borrow", "rope"])
def test_reject_before_native_writes(bad):
    model, rows, old, launches = example()
    if bad == "alias":
        rows[1] = replace(rows[1], attention=rows[0].attention)
    if bad == "depth":
        model._rlt.stages.cycles = 3
    if bad == "unshared":
        model.layers[-1].mlp = object()
    if bad == "capacity":
        model.vllm_config.scheduler_config.max_num_batched_tokens -= 1
    if bad == "sp":
        model.layers[-1].use_sequence_parallel_moe = True
    if bad == "borrow":
        old[0] = model._rlt.buffers[0][: len(rows[1].hidden)]
    if bad == "rope":
        model.rope_frequency = torch.ones(3)
    with pytest.raises(ValueError):
        run_core_pair(model, *rows, old, experts=lambda *_: nullcontext())
    assert not launches
    assert all((buf == -1).all() for buf in model._rlt.buffers.values())


def test_attention_exception_restores_source_scratch_and_rope():
    model, rows, old, launches = example()
    window = model._rlt.stages.loop_layers
    model.attention_impls[0].position_rope = marker = object()
    rows[1] = replace(rows[1], rope=(torch.ones(1), torch.zeros(1)))

    def fault(*_):
        torch.testing.assert_close(model._rlt.buffers[0], old[0])
        assert model.attention_impls[0].position_rope is rows[1].rope
        raise RuntimeError("SFA failure")

    model.layers[window].self_attn = fault
    with pytest.raises(RuntimeError, match="SFA failure"):
        run_core_pair(model, *rows, old, experts=lambda *_: nullcontext())
    assert not launches
    assert model.attention_impls[0].position_rope is marker
    assert model.attention_impls[window].position_rope is None
    torch.testing.assert_close(model._rlt.buffers[0][:3, 0], rows[0].positions.int())
