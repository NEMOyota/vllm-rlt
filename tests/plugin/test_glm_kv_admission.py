"""Exercise the actual hybrid KV allocator with two competing prompts."""

import pytest

from tests.plugin._scheduler_helpers import complete, request
from tests.plugin.test_glm_loop import _glm54_model_config
from vllm_rlt.models.glm_loop.kv_admission import GlmKvAdmissionScheduler


@pytest.mark.parametrize("reserve", [False, True])
def test_admission_accounts_for_both_banks(scheduler_config_factory, reserve):
    config, kv = scheduler_config_factory(
        text_config=_glm54_model_config().hf_text_config,
        async_scheduling=True,
        max_num_batched_tokens=8,
        block_size=4,
        sliding_window=16,
        num_kv_blocks=6,
        long_prefill_token_threshold=4,
        reserve_full_input=reserve,
    )
    config.scheduler_config.enable_chunked_prefill = True
    scheduler = GlmKvAdmissionScheduler(config, kv, None, 4, 4)
    pool = scheduler._kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    scheduler.add_request(request("short", prompt=list(range(4)), max_tokens=1))
    scheduler.add_request(request("long", prompt=list(range(8)), max_tokens=1))
    first = scheduler.schedule()
    assert first.num_scheduled_tokens["short"] == 4
    assert ("long" in first.num_scheduled_tokens) is not reserve
    complete(scheduler, first)
    for _ in range(20):
        if not scheduler.has_request("long"):
            break
        step = scheduler.schedule()
        assert step.spans
        complete(scheduler, step)
    assert not scheduler.has_request("long") and not scheduler.has_request("short")
    assert pool.get_num_free_blocks() == initial


def test_admission_rejects_other_models(scheduler_config_factory):
    cfg, kv = scheduler_config_factory(async_scheduling=True)
    cfg.scheduler_config.enable_chunked_prefill = True
    with pytest.raises(ValueError, match="GLM"):
        GlmKvAdmissionScheduler(cfg, kv, None, 4, 4)
