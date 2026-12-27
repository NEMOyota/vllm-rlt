"""Hybrid prefix ownership exercised with vLLM's real block pool."""

import pytest
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import RequestStatus

from tests.plugin._scheduler_helpers import complete
from tests.plugin.test_glm_loop import _glm54_model_config
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.request import LoopRequest


@pytest.fixture
def cached(scheduler_factory):
    init_none_hash(sha256)
    scheduler = scheduler_factory(
        text_config=_glm54_model_config().hf_text_config,
        sliding_window=8,
        prefix=True,
        async_scheduling=True,
        max_num_batched_tokens=16,
        additional_config={"rlt_ascend_prefix_caching": True},
    )
    return scheduler


def _prompt(name, length=13, salt="tenant", suffix=99):
    return LoopRequest(
        request_id=name,
        prompt_token_ids=[*range(length - 1), suffix],
        sampling_params=SamplingParams(temperature=0, max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
        cache_salt=salt,
    )


STAGES = (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA)


@pytest.mark.parametrize("length,hit", [(3, 0), (4, 0), (5, 4), (12, 8), (13, 12), (16, 12)])
def test_cache_commit_and_query_tail(cached, length, hit):
    source = _prompt("source", length)
    probe = _prompt("probe", length, suffix=42)
    kv = cached._kv_cache_manager
    before = kv.block_pool.get_num_free_blocks()
    cached.add_request(source)
    for op in STAGES:
        plan = cached.schedule()
        assert plan.op is op
        assert kv.get_computed_blocks(probe)[1] == 0
        complete(cached, plan)
    assert kv.get_computed_blocks(probe)[1] == hit
    assert kv.get_computed_blocks(_prompt("cold", length, salt="other"))[1] == 0
    cached.add_request(probe)
    for op in STAGES:
        plan = cached.schedule()
        assert plan.op is op
        (span,) = plan.spans
        assert (span.token_start, span.token_count) == (hit, length - hit)
        complete(cached, plan)
    assert kv.block_pool.get_num_free_blocks() == before
    assert cached.reset_prefix_cache()
    assert kv.get_computed_blocks(_prompt("after", length))[1] == 0


@pytest.mark.parametrize("stop_after", [1, 2, 3])
def test_cancel_before_coda_never_publishes(cached, stop_after):
    kv = cached._kv_cache_manager
    before = kv.block_pool.get_num_free_blocks()
    cached.add_request(_prompt("source"))
    for op in STAGES[:stop_after]:
        plan = cached.schedule()
        assert plan.op is op
        complete(cached, plan)
    cached.finish_requests("source", RequestStatus.FINISHED_ABORTED)
    assert kv.get_computed_blocks(_prompt("probe"))[1] == 0
    assert kv.block_pool.get_num_free_blocks() == before
