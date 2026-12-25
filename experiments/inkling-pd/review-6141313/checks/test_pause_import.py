"""Replay r5053331249 with a real scheduler and allocator. Simulate only the receipt."""

from vllm.v1.core.sched.interface import PauseState

from tests.plugin.conftest import scheduler_config_factory  # noqa: F401
from tests.plugin.test_pd_nixl import acknowledge, pair, prepare  # noqa: F401


def test_pause_finish_before_first_install(pair):
    _, decoder = pair
    request = prepare(pair, length=13, max_tokens=1)
    submit = decoder.schedule()
    assert submit.kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
    table = decoder._kv_cache_manager.get_block_ids("dest")
    decoder.set_pause_state(PauseState.PAUSED_NEW)
    acknowledge(decoder, finished_recving={"dest"})
    for index in range(10):
        output = decoder.schedule()
        print(
            f"step={index} status={request.status.name} "
            f"has_requests={decoder.has_requests()} "
            f"computed={request.num_computed_tokens} "
            f"scheduled={output.total_num_scheduled_tokens}"
        )
        if output.spans:
            assert output.total_num_scheduled_tokens == 1
            assert output.spans[0].token_start == 13
            assert output.scheduled_new_reqs[0].block_ids == table
            stats = request.prefill_stats
            assert stats.num_external_cached_tokens == 13
            assert stats.num_local_cached_tokens == 0
            assert stats.num_computed_tokens == 1
            return
    raise AssertionError("completed import did not reach first installation during PAUSED_NEW")
