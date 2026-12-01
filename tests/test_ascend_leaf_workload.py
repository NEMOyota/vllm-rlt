"""Host-side calibration and timing isolation for the W3-like revisit."""

import pytest

from benchmarks import ascend_leaf_eviction as bench
from vllm_rlt.core.kv_cache_manager import KVCacheManager


@pytest.mark.parametrize("extra_group", [-1, 0, 1])
def test_w3_surviving_frontier_tracks_physical_pool(extra_group):
    blocks = bench.W3_POOL + extra_group * bench.DEPTHS
    cache = KVCacheManager(1, 1, 4, blocks, 16, 4, enable_prefix_caching=True)
    donor = list(range(4096))
    pressure = [9999] * 4096
    target = donor[:4080] + [333] * 16
    paths = dict(donor=donor, pressure=pressure)

    def publish(rid, tokens):
        assert cache.allocate(rid, len(tokens))
        cache.mark_imported_prefix(rid, len(tokens))
        cache.publish_prefix(rid, tokens, len(tokens))
        cache.free(rid)

    publish("donor", donor)
    with bench.pressure_audit(cache, paths) as calls:
        publish("pressure", pressure)
    survived = 192 + extra_group
    assert len(calls[0]["freed_blocks"]) == (256 - survived) * 4
    assert calls[0]["index_after_claim"]["reachable"] == survived
    assert calls[0]["eviction_thread_cpu_ms"] > 0
    copy = bench.allocator_snapshot(cache)
    prefix = cache.lookup_prefix(target)
    assert len(prefix) == survived
    assert cache.allocate("revisit", 4096 + 128 - 1, prefix=prefix)
    tables = cache.plane_block_tables("revisit")
    cache.free("revisit")
    owners, entries = list(cache._refs), cache._prefixes.copy()
    replay = bench.revisit_replay(copy, target, 128, paths, tables)
    assert replay["matches_live_allocation"] and replay["drained"]
    assert replay["calls"][0]["evicted_pages"] == 264 - survived
    assert owners == cache._refs and entries == cache._prefixes
