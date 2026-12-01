"""Measure disjoint publication boundaries and audit real page hashes in separate runs."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

ENTRIES = ("publish_prefix", "poll_prefixes", "publish_generated_prefix")


@contextmanager
def observe_publication(cache, mode):
    """Outermost attribution matches 7bf4733. Track nested invocations separately."""
    counting = mode == "counts"
    entries = {
        name: dict(calls=0, outer_calls=0, **({"hashes": 0} if counting else {"wall_ns": 0}))
        for name in ENTRIES
    }
    audit = dict(entries=entries)
    outer = owner = None
    lookup_depth = 0
    rebuilding = False
    seen = {}
    incremental = hasattr(cache, "_index_prefix")
    if counting:
        audit.update(
            lookup_hashes=0,
            evictions=0,
            repeated_publication_hashes=0,
            epoch_invalidations=0 if incremental else None,
            epoch_rehashes=0 if incremental else None,
        )

    def boundary(name):
        original = getattr(cache, name)

        def call(*args, **kwargs):
            nonlocal outer, owner
            row = entries[name]
            row["calls"] += 1
            previous, previous_owner = outer, owner
            if outer is None:
                outer = name
                row["outer_calls"] += 1
            if counting and not incremental and name != "poll_prefixes":
                owner = cache._allocations[args[0]]
            start = perf_counter_ns() if previous is None and not counting else None
            try:
                return original(*args, **kwargs)
            finally:
                if start is not None:
                    row["wall_ns"] += perf_counter_ns() - start
                outer, owner = previous, previous_owner

        return call

    with ExitStack() as stack:
        for name in ENTRIES:
            stack.enter_context(patch.object(cache, name, boundary(name)))
        if counting:
            original_keys = cache._prefix_keys
            original_lookup = cache.lookup_prefix
            original_pop = cache._pop_prefix

            def keys(*args, **kwargs):
                for key in original_keys(*args, **kwargs):
                    if outer is None:
                        if not lookup_depth:
                            raise RuntimeError("unattributed prefix hash")
                        audit["lookup_hashes"] += 1
                    else:
                        if owner is None:
                            raise RuntimeError("publication hash without allocation")
                        entries[outer]["hashes"] += 1
                        # Retain owner identity across free and possible Python id reuse.
                        ident = id(owner)
                        if ident not in seen:
                            seen[ident] = (owner, set())
                        history = seen[ident][1]
                        if key in history:
                            audit["repeated_publication_hashes"] += 1
                            if rebuilding:
                                audit["epoch_rehashes"] += 1
                        history.add(key)
                    yield key

            def lookup(*args, **kwargs):
                nonlocal lookup_depth
                lookup_depth += 1
                try:
                    return original_lookup(*args, **kwargs)
                finally:
                    lookup_depth -= 1

            def pop(key):
                blocks = original_pop(key)
                audit["evictions"] += 1
                return blocks

            for name, fn in (
                ("_prefix_keys", keys),
                ("lookup_prefix", lookup),
                ("_pop_prefix", pop),
            ):
                stack.enter_context(patch.object(cache, name, fn))
            if incremental:
                original_index = cache._index_prefix

                def index(allocation, prompt, generated, length):
                    nonlocal owner, rebuilding
                    previous = owner, rebuilding
                    owner = allocation
                    rebuilding = bool(
                        length >= cache.block_size
                        and allocation.prefix_keys
                        and allocation.prefix_epoch != cache._prefix_epoch
                    )
                    audit["epoch_invalidations"] += int(rebuilding)
                    try:
                        return original_index(allocation, prompt, generated, length)
                    finally:
                        owner, rebuilding = previous

                stack.enter_context(patch.object(cache, "_index_prefix", index))
        yield audit
    metric = "hashes" if counting else "wall_ns"
    audit["total_" + metric] = sum(row[metric] for row in entries.values())


def drain_audit(cache):
    expected = Counter(b for pages in cache._prefixes.values() for b in pages)
    free = {i for i, n in enumerate(cache._refs) if n == 0}
    issues = []
    if cache._allocations or cache._pending_prefixes:
        issues.append("outstanding allocations or publications")
    if any(expected[i] != n for i, n in enumerate(cache._refs)) or any(
        i < 0 or i >= cache.num_blocks for i in expected
    ):
        issues.append("physical references differ from cache-only ownership")
    if len(cache._free_blocks) != len(free) or set(cache._free_blocks) != free:
        issues.append("inconsistent free list")
    return dict(
        pool_blocks=cache.num_blocks,
        cache_entries=len(cache._prefixes),
        cache_only_blocks=len(expected),
        free_blocks=len(free),
        issues=issues,
    )
