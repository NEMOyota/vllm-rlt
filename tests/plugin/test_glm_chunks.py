"""Drive the actual async scheduler, including hybrid full/window KV allocation."""

import pytest

from tests.plugin._scheduler_helpers import complete, request
from tests.plugin.test_glm_loop import _glm54_model_config
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.chunk_scheduler import GlmChunkScheduler, prefill_budget


@pytest.mark.parametrize("maximum,page", [(2048, 128), (32, 128), (510, 64)])
def test_chunk_bound_and_monotonicity(maximum, page):
    sizes = [prefill_budget(maximum, 32, n, page) for n in range(34)]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] == maximum and sizes[-1] == min(page, maximum)
    if maximum >= page:
        assert all(b % page == 0 for b in sizes[1:])


def make(factory, *, enabled=True):
    config, cache = factory(
        async_scheduling=True,
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=128,
        block_size=4,
        sliding_window=8,
        text_config=_glm54_model_config().hf_text_config,
        num_kv_blocks=256,
    )
    config.scheduler_config.enable_chunked_prefill = enabled
    return GlmChunkScheduler(config, cache, None, 4)


def test_guard_chunk_mode(scheduler_config_factory):
    with pytest.raises(ValueError, match="chunked prefill"):
        make(scheduler_config_factory, enabled=False)


def test_nonfinal_chunks_never_sample_and_limits_recover(scheduler_config_factory):
    scheduler = make(scheduler_config_factory)
    decodes = [request(f"d{i}", prompt=[1, 2], max_tokens=6) for i in range(2)]
    for req in decodes:
        scheduler.add_request(req)
    for _ in range(4):
        complete(scheduler, scheduler.schedule(), token=23)
    assert all(r.num_output_tokens == 1 for r in decodes)
    assert scheduler._prefill_capacity() == 8
    long = request("long", prompt=list(range(57)), max_tokens=2)
    scheduler.add_request(long)
    starts = []
    samples = []
    for _ in range(200):
        if not scheduler.has_requests():
            break
        plan = scheduler.schedule()
        for span in plan.spans:
            if span.request_id != "long" or not span.prefill:
                continue
            if plan.op is LoopOp.PRELUDE:
                starts.append((span.token_start, span.token_count))
            if span.sample:
                samples.append((plan.op, span.token_end))
        complete(scheduler, plan, token=31)
    assert not scheduler.has_requests()
    assert [n for start, count in starts for n in range(start, start + count)] == list(range(57))
    assert samples == [(LoopOp.CODA, 57)]
    assert scheduler._prefill_capacity() == 16
    assert {8, 16}.issubset(scheduler.prefill_budget_counts)
    assert long.num_output_tokens == 2
    assert all(r.num_output_tokens == 6 for r in decodes)
