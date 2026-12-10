"""Targeted scheduler diagnostic. The abort arm is expected to expose the frozen defect."""

import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


@pytest.mark.parametrize("abort", [False, True], ids=["normal", "abort"])
def test_sample_reservation_discharged(scheduler_factory, abort):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(async_scheduling=True)
    req = request("sample", loops=1, max_tokens=2)
    scheduler.add_request(req)
    for _ in range(7):
        complete(scheduler, scheduler.schedule())
    pending = scheduler.schedule()
    assert pending.op is LoopOp.CODA and pending.spans[0].sample
    assert req.num_output_placeholders == 1
    if abort:
        scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
        assert scheduler.has_request(req.request_id)
    delivered = complete(scheduler, pending, token=43)
    assert bool(delivered) != abort
    assert not scheduler.has_request(req.request_id)
    assert not any(scheduler._kv_cache_manager.get_block_ids(req.request_id))
    assert req.num_output_placeholders == 0
