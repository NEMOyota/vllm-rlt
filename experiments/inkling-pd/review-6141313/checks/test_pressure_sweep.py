"""Additional CPU checks. No model forward or device registration."""

import math
import pytest
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import RequestStatus
from tests.plugin.conftest import scheduler_config_factory
from tests.plugin.test_pd_nixl import acknowledge, prepare, config_for
from tests.plugin._scheduler_helpers import complete
from vllm_rlt.core.pd_nixl import InklingNixlScheduler


@pytest.mark.parametrize("blocks", [11, 12, 13, 14, 15, 16, 17, 20, 32, 64])
@pytest.mark.parametrize("swa", [4, 8])
@pytest.mark.parametrize("cap", [None, 1, 2, 3])
@pytest.mark.parametrize("variant", ["normal", "cancel", "pause"])
def test_one_slot(scheduler_config_factory, blocks, swa, cap, variant):
    def make(role, n):
        cfg, kv = config_for(
            scheduler_config_factory,
            role,
            max_num_seqs=1,
            num_kv_blocks=n,
            sliding_window_block_size=swa,
            max_inflight=cap,
        )
        return InklingNixlScheduler(cfg, kv, None, math.lcm(4, swa), 4)

    p, d = pair = make("kv_producer", 96), make("kv_consumer", blocks)
    try:
        pools = [s._kv_cache_manager.block_pool for s in pair]
        initial = [b.get_num_free_blocks() for b in pools]
        a = prepare(pair, 13, rid="a", max_tokens=9)
        assert d.schedule().kv_connector_metadata.reqs_to_recv["a"].awaiting_kvs
        acknowledge(d, finished_recving={"a"})
        acknowledge(p, finished_sending={"source-a"})
        first = d.schedule()
        assert first.spans and first.scheduled_new_reqs[0].req_id == "a"
        complete(d, first)
        b = prepare(pair, 15, rid="b", max_tokens=2)
        c = prepare(pair, 5, rid="c", max_tokens=3)
        started = set()
        pause = False
        for j in range(200):
            if not d.has_requests():
                if pause:
                    d.set_pause_state(PauseState.UNPAUSED)
                    pause = False
                    continue
                break
            out = d.schedule()
            if out.kv_connector_metadata is not None:
                arrivals = {
                    k for k, v in out.kv_connector_metadata.reqs_to_recv.items() if v.awaiting_kvs
                }
                assert started.isdisjoint(arrivals)
                started.update(arrivals)
                assert not (arrivals and pause)
                if arrivals:
                    if variant == "cancel" and "b" in arrivals:
                        d.finish_requests("b", RequestStatus.FINISHED_ABORTED)
                        assert d._kv_cache_manager.get_block_ids("b")[0]
                    elif variant == "pause" and "b" in arrivals:
                        d.set_pause_state(PauseState.PAUSED_NEW)
                        pause = True
                    acknowledge(d, finished_recving=arrivals)
                    acknowledge(p, finished_sending={"source-" + rid for rid in arrivals})
                else:
                    complete(d, out)
            else:
                assert len(out.spans) <= 1
                complete(d, out, 42)
            held = sum(d._holds_waiting_kv(s.request) for s in d._request_states.values())
            running = sum(
                s.request.status == RequestStatus.RUNNING for s in d._request_states.values()
            )
            assert running <= 1
            assert held + len(d._submitted) <= (cap or 1)
        assert not d.has_requests() and not d._receives and not d._submitted
        assert started == {"b", "c"}
        assert a.is_finished() and b.is_finished() and c.is_finished()
        assert all(len(req.output_token_ids) == req.max_tokens for req in (a, c))
        assert len(b.output_token_ids) == (0 if variant == "cancel" else 2)
        assert initial == [pool.get_num_free_blocks() for pool in pools]
    finally:
        p.shutdown()
        d.shutdown()
