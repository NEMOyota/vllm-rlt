"""Phase 2 cohorts on either frozen runtime. All hardware access stays in workers."""

import hashlib
import json
import math
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields
from statistics import mean
from time import perf_counter, process_time
from unittest.mock import patch

from benchmarks.ascend_prefix_benefit import WORKLOADS, workload_inputs
from benchmarks.p109_publication import drain_audit, observe_publication
from benchmarks.preemption import percentile
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.engine.stage_engine import StageEngine

SEED = 797543261
# Original physical budgets; W4 keeps its 1024-token step budget at resident cap 32.
BUDGET = {"W1": 128, "W2": 4096, "W3": 256, "W4": 1024, "W5": 2048}


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def pool(w):
    return (w.residents + 1) * 4 * math.ceil((w.length + w.outputs - 1) / 16)


def sample(n):
    return SamplingParams(
        max_tokens=n, temperature=0, min_loops=4, max_loops=4, exit_threshold=1.0, ignore_eos=True
    )


def engine(model, arm, blocks, residents, budget, chunk=256, *, paged_prefill=True):
    config = dict(packed_prefill=True, multi_stream=False, use_uva=False)
    if "ascend_paged_prefill" in {f.name for f in fields(ExecutionConfig)}:
        config["ascend_paged_prefill"] = paged_prefill
    elif arm != "A":
        raise RuntimeError("candidate paged FIA unavailable")
    return StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(
            block_size=16, num_blocks=blocks, enable_prefix_caching=arm in "CD"
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=residents, max_num_batched_tokens=budget, prefill_chunk_size=chunk
        ),
        execution_config=ExecutionConfig(**config),
    )


def check_drained(e, clear=False):
    c = e.cache_manager
    c.poll_prefixes()
    result = drain_audit(c)
    result.update(
        live_requests=len(c._allocations),
        live_blocks=c.num_used_blocks,
        pending_publications=len(c._pending_prefixes),
        unfinished=e.has_unfinished_requests(),
    )
    if result["issues"] or result["live_blocks"] or result["unfinished"]:
        raise AssertionError(f"drain: {result}")
    if clear:
        while c._prefixes:
            c._drop_refs(c._evict_prefix())
        if any(c._refs) or len(set(c._free_blocks)) != c.num_blocks:
            raise AssertionError("pool not fully reclaimed")
        result["reclaimed_pool"] = c.num_blocks
    return result


def distribution(values):
    if not values:
        return None
    return dict(
        mean=mean(values),
        p50=percentile(values, 0.5),
        p95=percentile(values, 0.95),
        p99=percentile(values, 0.99),
    )


def cache_tree(c):
    # Every child has at most one parent. Check that every parent link reaches a resident root.
    entries = set(c._prefixes)
    parents = getattr(c, "_prefix_parents", {})
    good = set()
    for key in entries:
        path = set()
        while key in entries and key not in path and key not in good:
            path.add(key)
            if key not in parents:
                good.update(path)
                break
            key = parents[key]
        if key in good:
            good.update(path)
    if Counter(parents.values()) != getattr(c, "_prefix_child_counts", {}):
        raise AssertionError("prefix child counts differ from parent links")
    return len(entries - good)


@contextmanager
def management(e, prompts):
    c = e.cache_manager
    counters = dict(
        reclaimed_physical=0,
        admission={},
        model_submit_host_s=0.0,
        sdpa_calls=0,
        peak_active_blocks=0,
        peak_occupied_blocks=0,
        peak_resident=0,
        hash_metadata_peak_bytes=0,
    )
    import sys

    def snapshot():
        physical = {b for a in c._allocations.values() for t in a.block_tables for b in t}
        for k, v in (
            ("peak_active_blocks", len(physical)),
            ("peak_occupied_blocks", c.num_blocks - len(c._free_blocks)),
            ("peak_resident", len(c._allocations)),
        ):
            counters[k] = max(counters[k], v)
        keys_size = sum(
            sys.getsizeof(v)
            for a in c._allocations.values()
            for v in (getattr(a, "prefix_keys", None), getattr(a, "prefix_snapshot", None))
            if v is not None
        )
        counters["hash_metadata_peak_bytes"] = max(counters["hash_metadata_peak_bytes"], keys_size)

    allocate, submit, claim, drop = c.allocate, e.executor.submit, c._claim, c._drop_refs

    from benchmarks.ascend_resident_observer import audit_pages

    keys_by_id = {rid: list(c._prefix_keys(tokens)) for rid, tokens in prompts.items()}
    counters["verified_admissions"] = 0

    def allocate_at(rid, *args, **kw):
        hit = tuple(kw.get("prefix", ()))
        if any(c._prefixes.get(key) != page for key, page in zip(keys_by_id[rid], hit)):
            raise AssertionError("logical prefix key differs from physical admission table")

        ok = allocate(rid, *args, **kw)
        if ok:
            counters["admission"][rid] = perf_counter()
            if tuple(zip(*c.plane_block_tables(rid)))[: len(hit)] != hit:
                raise AssertionError("shared pages differ from admission lookup")
            audit_pages(c, keys_by_id)
            counters["verified_admissions"] += 1
            snapshot()
        return ok

    events = []

    def measure_submit(*args, **kw):
        snapshot()
        if c.device.type == "npu":
            import torch

            begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            begin.record()

        start = perf_counter()
        try:
            return submit(*args, **kw)
        finally:
            counters["model_submit_host_s"] += perf_counter() - start
            if c.device.type == "npu":
                end.record()
                events.append((args[0].phase.value, begin, end))

    def reclaim(*args, **kw):
        def release(blocks):
            blocks = tuple(blocks)
            counters["reclaimed_physical"] += sum(c._refs[b] == 1 for b in blocks)
            drop(blocks)

        with patch.object(c, "_drop_refs", release):
            return claim(*args, **kw)

    with ExitStack() as stack:
        for obj, name, call in (
            (c, "allocate", allocate_at),
            (e.executor, "submit", measure_submit),
            (c, "_claim", reclaim),
        ):
            stack.enter_context(patch.object(obj, name, call))
        from vllm_rlt.kernels import ascend_attention

        attend = ascend_attention._attend

        def counted_sdpa(*a, **kw):
            counters["sdpa_calls"] += 1
            return attend(*a, **kw)

        stack.enter_context(patch.object(ascend_attention, "_attend", counted_sdpa))
        if hasattr(c, "_pop_prefix"):
            pub = stack.enter_context(observe_publication(c, "counts"))
        else:
            # Record actual entry calls on the upstream OFF path.
            pub = dict(
                total_hashes=0, entries={}, lookup_hashes=0, evictions=0, epoch_invalidations=None
            )

            def watch(name):
                fn = getattr(c, name)

                def call(*a, **kw):
                    row = pub["entries"].setdefault(name, {"calls": 0})
                    row["calls"] += 1
                    return fn(*a, **kw)

                return call

            for name in ("publish_prefix", "poll_prefixes"):
                stack.enter_context(patch.object(c, name, watch(name)))
            keys = c._prefix_keys

            def count_keys(*a, **kw):
                for key in keys(*a, **kw):
                    pub["total_hashes"] += 1
                    yield key

            stack.enter_context(patch.object(c, "_prefix_keys", count_keys))
        # All runtime publication wall windows are disjoint (outermost attribution).
        pub_ms = {}
        active = False

        def timed(name):
            fn = getattr(c, name)

            def call(*a, **kw):
                nonlocal active
                if active:
                    return fn(*a, **kw)
                active = True
                start = perf_counter()
                try:
                    return fn(*a, **kw)
                finally:
                    pub_ms[name] = pub_ms.get(name, 0) + (perf_counter() - start) * 1000
                    active = False

            return call

        for name in ("publish_prefix", "poll_prefixes", "publish_generated_prefix"):
            if hasattr(c, name):
                stack.enter_context(patch.object(c, name, timed(name)))
        counters.update(publication=pub, publication_ms=pub_ms)
        yield counters
    # cohort() synchronizes the stream before leaving the diagnostic window.
    phase_ms = Counter()
    for phase, begin, end in events:
        phase_ms[phase] += begin.elapsed_time(end)
    counters["model_submit_stream_ms_by_phase"] = dict(phase_ms) if events else None


def cohort(e, prompts, n, tag, audit=False):
    """RequestOutput is cumulative. Timestamp each newly visible token on step return."""
    c = e.cache_manager
    strategy = getattr(c.attention, "packed_pool_prefill", None)
    kernel = c.attention.kernel
    ids = [f"{tag}-{i}" for i in range(len(prompts))]
    before_fia = getattr(strategy, "calls", 0)
    before_sdpa = getattr(kernel, "sdpa_calls", None)
    before_hits = c.prefix_hits
    started, finished, outputs, spans = {}, {}, {}, {}
    arrivals = {rid: [] for rid in ids}
    params = sample(n)
    e.model_runner.synchronize()
    with ExitStack() as stack:
        details = (
            stack.enter_context(management(e, dict(zip(ids, prompts, strict=True))))
            if audit
            else None
        )
        start = perf_counter()
        cpu = process_time()
        for rid, tokens in zip(ids, prompts, strict=True):
            started[rid] = perf_counter()
            e.add_request(rid, tokens, params)
        batch_count = 0
        while e.has_unfinished_requests():
            result = e.step()
            visible = perf_counter()
            sched = e.last_schedule
            if sched and sched.phase.value == "prefill":
                batch_count += 1
                for item in sched.requests:
                    spans.setdefault(item.request.request_id, []).append(
                        [item.token_start, item.token_count]
                    )
            for out in result:
                rid = out.request_id
                times = arrivals[rid]
                times.extend([visible] * (len(out.token_ids) - len(times)))
                if out.finished:
                    finished[rid] = visible
                    outputs[rid] = dict(
                        ids=out.token_ids, depths=out.exit_depths, finish=out.finish_reason
                    )
        e.model_runner.synchronize()
        wall = perf_counter() - start
        cpu = process_time() - cpu
    expected = set(ids)
    if set(outputs) != expected or set(spans) != expected:
        raise AssertionError("missing completion or prefill")
    if any(
        len(x["ids"]) != n or x["finish"] != "length" or x["depths"] != [4] * n
        for x in outputs.values()
    ):
        raise AssertionError("invalid output length, exit depth or finish reason")
    hits = [spans[rid][0][0] for rid in ids]
    actual = sum(k for items in spans.values() for _, k in items)
    logical = sum(map(len, prompts))
    if sum(hits) != c.prefix_hits - before_hits or actual + sum(hits) != logical:
        raise AssertionError("disagreement between hit counter and scheduled rows")
    ttft = [1000 * (arrivals[r][0] - started[r]) for r in ids]
    e2e = [1000 * (finished[r] - started[r]) for r in ids]
    itl = [1000 * (b - a) for r in ids for a, b in zip(arrivals[r], arrivals[r][1:])]
    tpot = [(all_ms - first) / (n - 1) for all_ms, first in zip(e2e, ttft)] if n > 1 else []
    if details is not None:
        adm = details.pop("admission")
        details["queue_ms"] = distribution([1000 * (adm[r] - started[r]) for r in ids])
        details["admission_to_finish_ms"] = distribution(
            [1000 * (finished[r] - adm[r]) for r in ids]
        )
        details["resident_mean"] = sum(finished[r] - adm[r] for r in ids) / wall
        details["unreachable"] = cache_tree(c)
        if details["unreachable"]:
            raise AssertionError("unreachable indexed pages")
    return dict(
        input_sha=digest(prompts),
        outputs=[outputs[r] for r in ids],
        hits=hits,
        raw=dict(ttft_ms=ttft, itl_ms=itl, tpot_ms=tpot, e2e_ms=e2e),
        spans=spans,
        wall_s=wall,
        process_cpu_s=cpu,
        rows=actual,
        chunks=sum(map(len, spans.values())),
        prefill_batches=batch_count,
        hit_rate=sum(hits) / logical,
        request_s=len(ids) / wall,
        output_tok_s=len(ids) * n / wall,
        input_output_tok_s=(logical + len(ids) * n) / wall,
        prefill_tok_s=actual / wall,
        latency={
            k: distribution(v) for k, v in dict(ttft=ttft, itl=itl, tpot=tpot, e2e=e2e).items()
        },
        fia=getattr(strategy, "calls", 0) - before_fia,
        sdpa=(
            kernel.sdpa_calls - before_sdpa
            if before_sdpa is not None
            else details["sdpa_calls"]
            if details is not None
            else None
        ),
        audit=details,
        drain=check_drained(e),
    )


def performance(model, name, arm, audit, *, paged_prefill=True, observer=None):
    from dataclasses import asdict

    import torch

    w = WORKLOADS[name]
    e = engine(model, arm, pool(w), w.clients, BUDGET[name], paged_prefill=paged_prefill)
    try:
        wd, wt, _ = workload_inputs(w, ~SEED, model.config.vocab_size)
        donor, targets, expected = workload_inputs(w, SEED, model.config.vocab_size)
        cohort(e, [wd], 1, "warm-donor")
        cohort(e, wt[: w.residents], w.outputs, "warm")
        check_drained(e, clear=True)
        primer = None
        if arm == "D":
            primer = cohort(e, [donor[: w.prefix]], 1, "primer")
            if primer["hits"] != [0]:
                raise AssertionError("primer unexpectedly hit")
        torch.npu.reset_peak_memory_stats()
        with observer(e) if observer is not None else nullcontext():
            row = cohort(e, targets, w.outputs, "target", audit)
        row.update(
            peak_allocated_bytes=torch.npu.max_memory_allocated(),
            pool_bytes=e.cache_manager.bytes_per_block * pool(w),
        )
        if arm in "AB" and any(row["hits"]) or arm == "D" and row["hits"] != expected:
            raise AssertionError("incorrect actual hit lengths")
        if arm in "AB" and row["drain"]["cache_entries"]:
            raise AssertionError("OFF arm published cache entries")
        if audit:
            from benchmarks.ascend_leaf_eviction import inventory

            histories = {
                f"target-{i}": p + o["ids"][:-1]
                for i, (p, o) in enumerate(zip(targets, row["outputs"], strict=True))
            }
            if primer:
                histories["primer"] = donor[: w.prefix]
            inv = inventory(e.cache_manager, histories)
            row["audit"]["unreachable_by_history"] = inv["unreachable"]
            if inv["unreachable"]:
                raise AssertionError("resident keys unreachable from the known histories")
        inclusive = row["wall_s"] + (primer["wall_s"] if primer else 0)
        row.update(
            primer_s=primer["wall_s"] if primer else 0,
            inclusive_wall_s=inclusive,
            inclusive_output_tok_s=w.clients * w.outputs / inclusive,
            inclusive_request_s=w.clients / inclusive,
            skipped_prefill_rows=sum(row["hits"]),
            config=dict(
                pool=pool(w),
                resident_limit=w.clients,
                budget=BUDGET[name],
                block=16,
                chunk=256,
                precision="bf16",
                hf32=False,
                execution=asdict(e.execution_config),
                scheduler=asdict(e.scheduler.config),
            ),
        )
        return row
    finally:
        e.close()
