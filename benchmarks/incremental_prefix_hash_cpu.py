"""Exercise the checkout's real KV index. Worker for benchmarks.incremental_prefix_hash."""

import hashlib
import sys
from collections import Counter, OrderedDict, defaultdict
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace
from unittest.mock import patch

from vllm_rlt.core import kv_cache_manager as kv

BLOCK, CHUNK = 16, 256
LENGTHS = (1024, 4096, 8192, 32768, 131072)


class CountIndex(OrderedDict):
    probes = 0

    def __contains__(self, key):
        self.probes += 1
        return super().__contains__(key)


def chain_bytes(cache):
    # Count additional live containers and digest objects, deduplicated against index keys.
    keys = {id(key) for key in cache._prefixes}
    lists = [
        a.prefix_keys
        for a in cache._allocations.values()
        if getattr(a, "prefix_keys", None) is not None
    ]
    extra = {id(key): key for chain in lists for key in chain if id(key) not in keys}
    return sum(map(sys.getsizeof, lists)) + sum(map(sys.getsizeof, extra.values()))


def state(cache, histories):
    refs = Counter(b for g in cache._prefixes.values() for b in g)
    for a in cache._allocations.values():
        refs.update(b for t in a.block_tables for b in t)
    assert all(refs[i] == n for i, n in enumerate(cache._refs))
    assert set(cache._free_blocks) == {i for i, n in enumerate(cache._refs) if not n}
    assert len(set(cache._free_blocks)) == len(cache._free_blocks)
    parents = cache._prefix_parents
    assert all(k in cache._prefixes and p in cache._prefixes for k, p in parents.items())
    assert dict(Counter(parents.values())) == cache._prefix_child_counts
    hits = {rid: len(cache.lookup_prefix(ids + [-1])) * BLOCK for rid, ids in histories.items()}
    signature = hashlib.sha256()
    for key, group in cache._prefixes.items():
        signature.update(key + parents.get(key, b"") + repr(group).encode())
    signature.update(repr((cache._refs, cache._free_blocks)).encode())
    return dict(hits=hits, entries=len(cache._prefixes), signature=signature.hexdigest())


def run_case(length, kind, count):
    generated = list(range(length, length + 1025)) if kind == "generated" else []
    total = length + max(0, len(generated) - 1)
    blocks = total // BLOCK * 4
    multi = kind in ("interleaved", "pressure")
    pool = blocks * (3 if multi else 1)
    cache = kv.KVCacheManager(24, 1, 1, pool, BLOCK, 4, enable_prefix_caching=True)
    prompts = {"a": list(range(length))}
    if multi:
        # Common first quarter, then diverge. Both allocations own private storage.
        prompts["b"] = prompts["a"][: length // 4] + list(
            range(2 * length, 2 * length + 3 * length // 4)
        )
    for rid in prompts:
        assert cache.allocate(rid, total)
    hashes = 0

    def sha(data):
        nonlocal hashes
        hashes += 1
        return hashlib.sha256(data)

    if count:
        cache._prefixes = CountIndex()
    accounting = defaultdict(Counter)

    def publish(phase, rid, fn, *args):
        if count:
            owner = cache._allocations[rid]
            invalid = bool(
                getattr(owner, "prefix_keys", ()) and owner.prefix_epoch != cache._prefix_epoch
            )
            old = len(owner.prefix_keys) if invalid else 0
            h, p = hashes, cache._prefixes.probes
            fn(rid, *args)
            accounting[phase].update(
                hashes=hashes - h,
                index_probes=cache._prefixes.probes - p,
                invalidations=int(invalid),
                rescanned_pages=old,
            )
        else:
            cpu, wall = process_time_ns(), perf_counter_ns()
            fn(rid, *args)
            elapsed = perf_counter_ns() - wall
            accounting[phase].update(wall_ns=elapsed, cpu_ns=process_time_ns() - cpu)
        accounting[phase]["calls"] += 1

    hook = patch.object(kv, "hashlib", SimpleNamespace(sha256=sha)) if count else nullcontext()
    evicted = pending_snapshot_peak = 0
    with hook:
        for end in range(CHUNK, length + 1, CHUNK):
            phase = "prefill"
            if kind == "pressure" and end == length // 2 + CHUNK:
                # Reclaim cold cache-only pages with two older live publisher chains.
                scratch = [-2] * length
                assert cache.allocate("scratch", length)
                cache.mark_imported_prefix("scratch", length)
                cache.publish_prefix("scratch", scratch, length)
                cache.free("scratch")
                before = len(cache._prefixes)
                assert cache.allocate("pressure", length // 2)
                evicted = before - len(cache._prefixes)
                assert evicted > 0
                cache.free("pressure")
                phase = "after_eviction"
            for rid, ids in prompts.items():
                cache.mark_imported_prefix(rid, end, start=end - CHUNK)
                if kind == "deferred":
                    event = SimpleNamespace(ready=False)
                    event.query = lambda: event.ready
                    publish("enqueue", rid, cache.publish_prefix, ids, end, event)
                    pending = cache._pending_prefixes
                    snapshot = (
                        pending[rid].owner.prefix_snapshot
                        if isinstance(pending, dict)
                        else pending[0][2]
                    )
                    pending_snapshot_peak = max(pending_snapshot_peak, sys.getsizeof(snapshot))
                    event.ready = True
                    publish("poll", rid, lambda _: cache.poll_prefixes())
                else:
                    publish(phase, rid, cache.publish_prefix, ids, end)
        if generated:
            cache.mark_imported_prefix("a", total, start=length)
            publish("finish", "a", cache.publish_generated_prefix, prompts["a"], generated)
    histories = dict(prompts)
    if generated:
        histories["a"] = prompts["a"] + generated[:-1]
    live = state(cache, histories)
    assert all(live["hits"][rid] == len(ids) for rid, ids in histories.items())
    metadata = chain_bytes(cache)
    snapshots = sum(
        sys.getsizeof(a.prefix_snapshot)
        for a in cache._allocations.values()
        if getattr(a, "prefix_snapshot", None) is not None
    )
    for rid in prompts:
        cache.free(rid)
    released = state(cache, histories)
    assert cache.num_used_blocks == 0 and not cache._allocations
    assert cache.allocate("drain", pool // 4 * BLOCK)
    cache.free("drain")
    assert not cache._prefixes and not any(cache._refs) and len(cache._free_blocks) == pool
    return dict(
        metrics=dict(accounting),
        live=live,
        released=released,
        evicted=evicted,
        chain_bytes=metadata,
        retained_snapshot_bytes=snapshots,
        peak_pending_snapshot_bytes=pending_snapshot_peak,
    )


def run(count):
    cases = [(n, "cold") for n in LENGTHS] + [
        (4096, k) for k in ("generated", "interleaved", "pressure", "deferred")
    ]
    return {f"{kind}-{n}": run_case(n, kind, count) for n, kind in cases}


def compare(rows):
    report = {}
    for case in rows["A"][0]:
        a, b = (rows[arm][0][case] for arm in ("A", "B"))
        checks = []
        for runs in rows.values():
            for run in runs:
                row = run[case]
                checks.append(all(row[k] == a[k] for k in ("live", "released", "evicted")))
        if case.startswith("cold-") or case.startswith("generated-"):
            chunks = int(case.split("-")[1]) // CHUNK
            checks.extend(
                [
                    a["metrics"]["prefill"]["hashes"]
                    == CHUNK // BLOCK * chunks * (chunks + 1) // 2,
                    b["metrics"]["prefill"]["hashes"] == CHUNK // BLOCK * chunks,
                ]
            )
        if case.startswith("generated-"):
            checks.extend(
                [a["metrics"]["finish"]["hashes"] == 320, b["metrics"]["finish"]["hashes"] == 64]
            )
        if case.startswith("deferred-"):
            checks.extend(
                [a["metrics"]["poll"]["hashes"] == 2176, b["metrics"]["poll"]["hashes"] == 256]
            )
        if case.startswith("interleaved-"):
            checks.extend(
                [
                    a["metrics"]["prefill"]["hashes"] == 4352,
                    b["metrics"]["prefill"]["hashes"] == 512,
                ]
            )
        if case.startswith("pressure-"):
            checks.append(b["metrics"]["after_eviction"]["invalidations"] == 2)
        for arm in ("A", "B"):
            checks.extend(
                m["hashes"] == m["index_probes"] for m in rows[arm][0][case]["metrics"].values()
            )
        report[case] = dict(
            status="PASS" if all(checks) else "FAIL",
            evicted=a["evicted"],
            hits=a["live"]["hits"],
            arms={},
        )
        for arm in ("A", "B"):
            count, *timings = (r[case] for r in rows[arm])
            phases = {}
            for phase, data in count["metrics"].items():
                phases[phase] = dict(data)
                for clock in ("wall", "cpu"):
                    phases[phase][clock + "_ms"] = median(
                        r["metrics"][phase][clock + "_ns"] / 1e6 for r in timings
                    )
            report[case]["arms"][arm] = dict(
                phases=phases,
                chain_bytes=count["chain_bytes"],
                retained_snapshot_bytes=count["retained_snapshot_bytes"],
                peak_pending_snapshot_bytes=count["peak_pending_snapshot_bytes"],
            )
    return report
