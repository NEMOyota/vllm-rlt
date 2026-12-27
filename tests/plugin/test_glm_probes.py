"""Request-local GLM depth and private KV on the actual async scheduler."""

import pytest
from vllm.v1.request import RequestStatus

from tests.plugin._scheduler_helpers import complete, request
from tests.plugin.test_glm_loop import _glm54_model_config
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.probe_scheduler import GlmProbeScheduler


def _scheduler(factory, *, enabled=True, prefix=False):
    config, kv = factory(
        text_config=_glm54_model_config().hf_text_config,
        async_scheduling=True,
        prefix=prefix,
        sliding_window=8,
        max_num_batched_tokens=8,
        long_prefill_token_threshold=4,
        additional_config={"rlt_ascend_probe_depths": enabled},
    )
    return GlmProbeScheduler(config, kv, None, 4, 4)


def test_depth_independent_histories_and_release(scheduler_config_factory):
    s = _scheduler(scheduler_config_factory)
    pool = s._kv_cache_manager.block_pool
    before = pool.get_num_free_blocks()
    depths = {"short": 1, "deep": 2, "normal": 2}
    history = {key: [] for key in depths}
    for name, loops in depths.items():
        s.add_request(
            request(
                name, loops=None if name == "normal" else loops, prompt=list(range(9)), max_tokens=2
            )
        )
    for _ in range(100):
        if not any(s.has_request(name) for name in depths):
            break
        plan = s.schedule()
        assert plan.spans
        if plan.op is LoopOp.CODA:
            assert len({sp.depth for sp in plan.spans}) == 1
        for sp in plan.spans:
            history[sp.request_id].append((sp.token_start, plan.op, sp.depth))
        complete(s, plan)
    for name, depth in depths.items():
        expected = (
            [(LoopOp.PRELUDE, 0)]
            + [(LoopOp.CORE, i) for i in range(depth)]
            + [(LoopOp.CODA, depth - 1)]
        )
        assert history[name] == [(start, op, d) for start in (0, 4, 8, 9) for op, d in expected]
        assert not s.has_request(name)
    assert pool.get_num_free_blocks() == before


def test_cancel_private_draft(scheduler_config_factory):
    s = _scheduler(scheduler_config_factory)
    pool = s._kv_cache_manager.block_pool
    before = pool.get_num_free_blocks()
    s.add_request(request("cancel", loops=1))
    for _ in range(2):
        complete(s, s.schedule())
    s.finish_requests("cancel", RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == before


def test_probe_requires_opt_in_and_isolation(scheduler_config_factory):
    with pytest.raises(ValueError, match="Opt into"):
        _scheduler(scheduler_config_factory, enabled=False)
    with pytest.raises(ValueError, match="private KV"):
        _scheduler(scheduler_config_factory, prefix=True)
