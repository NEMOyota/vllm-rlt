"""CPU allocator and native control metadata. No model or CUDA operations."""

from itertools import product
import pytest
from tests.plugin.conftest import scheduler_config_factory  # noqa: F401
from tests.plugin.test_pd_nixl import acknowledge, pair, prepare  # noqa: F401
from tests.plugin._scheduler_helpers import complete
from vllm.v1.request import RequestStatus
from vllm_rlt.core.loop_types import LoopOp

configs = [
    dict(
        block_size=f,
        sliding_window_block_size=w,
        num_kv_blocks=2100,
        max_model_len=4608,
        max_num_batched_tokens=512,
    )
    for f, w in product([4, 8], repeat=2)
]


@pytest.mark.parametrize("pair", configs, indirect=True)
@pytest.mark.parametrize("length", [*range(1, 63), 511, 512, 513, 4095, 4096, 4097])
def test_native_read_tables_and_release(pair, length):
    p, d = pair
    pools = [s._kv_cache_manager.block_pool for s in pair]
    initial = [b.get_num_free_blocks() for b in pools]
    req = prepare(pair, length, max_tokens=1)
    metadata = d.schedule().kv_connector_metadata
    read = metadata.reqs_to_recv[req.request_id]
    assert read.awaiting_kvs
    assert len(read.local_block_ids) == len(read.remote.block_ids) == len(d._groups) == 2
    tables = d._kv_cache_manager.get_block_ids(req.request_id)
    src = p._kv_cache_manager.get_block_ids("source")
    for group, table, source, local, remote in zip(
        d._groups, tables, src, read.local_block_ids, read.remote.block_ids, strict=True
    ):
        size = group.block_size
        prefix = (length + size - 1) // size
        expected = [i for i in table[:prefix] if i]
        assert expected == list(local) and expected
        assert all(i > 0 for i in local)
        assert len(table) == length // size + 1
        if length % size == 0:
            assert table[-1] not in local
        assert list(remote[-len(local) :]) == source[prefix - len(local) : prefix]
        assert all(i > 0 for i in remote[-len(local) :])
    assert not d.schedule().spans
    acknowledge(d, finished_recving={req.request_id})
    assert req.status == RequestStatus.WAITING
    acknowledge(p, finished_sending={"source"})
    assert not p.has_request("source")
    first = d.schedule()
    assert first.op is LoopOp.PRELUDE and first.spans[0].token_start == length
    assert first.scheduled_new_reqs[0].block_ids == tables
    complete(d, first)
    for _ in range(d.layout.num_loops + 1):
        complete(d, d.schedule())
    assert req.is_finished() and not d.has_request(req.request_id)
    assert [b.get_num_free_blocks() for b in pools] == initial
