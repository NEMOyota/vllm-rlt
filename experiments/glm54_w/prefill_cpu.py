"""Run with pytest against the unpacked product and its vLLM dependency on CPU."""

from types import SimpleNamespace as NS

import pytest
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import measure
from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.worker.ascend_prefill import PrefillPlan, capture_plan

pytest_plugins = ("tests.plugin.conftest",)


@pytest.mark.parametrize("topic", (*ap.V3, *ap.CAPACITY_TOPICS, "phase3"))
def test_options(topic, tmp_path):
    opts = ap.phase3_options() if topic == "phase3" else ap.engine_options(topic, "resident")
    args = AsyncEngineArgs(model=str(tmp_path), **opts)
    assert args.async_scheduling and args.tensor_parallel_size == 8
    assert args.gpu_memory_utilization == 0.96
    assert args.num_gpu_blocks_override is None and args.kv_cache_memory_bytes is None
    worker = {
        "phase3": "Phase3Worker",
        "pw_profile": "TraceWorker",
        "p12": "WindowTraceWorker",
    }.get(topic, "MemoryWorker")
    assert resolve_obj_by_qualname(opts["worker_extension_cls"]).__name__ == worker
    assert args.max_num_batched_tokens == 2048
    scheduler = resolve_obj_by_qualname(opts["scheduler_cls"])
    if topic in ap.BUDGET_TOPICS:
        expected = {
            "adaptive": "AdaptiveScheduler",
            "p11": "WindowScheduler",
            "p12": "ProfileWindowScheduler",
        }.get(topic, "BudgetScheduler")
        assert scheduler.__name__ == expected and issubclass(scheduler, LoopAsyncScheduler)
    else:
        assert scheduler is LoopAsyncScheduler


def glm_config(topic, scheduler_config_factory, monkeypatch):
    config, kv = scheduler_config_factory(
        architecture="GlmLoopForConditionalGeneration",
        text_config=NS(
            model_type="glm_loop_text",
            loop_prelude_layers=26,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=24,
            loop_swa_window=128,
            index_topk=2048,
        ),
        async_scheduling=True,
        max_model_len=4224,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        num_kv_blocks=832,
        block_size=128,
    )
    config.scheduler_config.enable_chunked_prefill = True
    config.parallel_config.tensor_parallel_size = 8
    config.parallel_config.data_parallel_size = 1
    opts = ap.phase3_options() if topic == "phase3" else ap.engine_options(topic, "resident")
    config.additional_config = opts["additional_config"]
    monkeypatch.setattr(current_platform, "device_type", "npu")
    return config, kv


@pytest.mark.parametrize(
    "topic,key",
    [(t, k) for t in ap.V3 for k in ap.TOPICS[t].cases]
    + [("phase3", k) for k, target in ap.TARGETS.items() if target[1] != 16]
    + [("capacity", k) for k in ap.capacity.TARGETS]
    + [("pure", k) for k in ap.pure_plan.TARGETS]
    + [("piecewise", c.key) for c in ap.PIECEWISE_PROBES]
    + [("pw_profile", c.key) for c in ap.PROFILE_PROBES]
    + [("pw_mix", c.key) for c in ap.PW_PROBES],
)
def test_stage_coverage(topic, key, scheduler_config_factory, monkeypatch):
    config, kv = glm_config(topic, scheduler_config_factory, monkeypatch)
    scheduler = LoopAsyncScheduler(config, kv, None, 128)
    assert scheduler._core_fcfs
    runner = NS(model_config=config.model_config, block_tables=NS(block_sizes=[128]))
    buckets, pages, *extra = capture_plan(config, runner)
    plan = PrefillPlan(buckets)
    if topic == "phase3":
        assert len(buckets) == 15
        assert all(b.requests < 16 for b in buckets)
    case = ap.CASES[key]
    prompts = ap.batch(case, {n: [[j] * n for j in range(64)] for n in (128, 1024, 4096)})
    target = None if topic in ap.PIECEWISE_TOPICS else ap.target_layout(key)
    starters = case.requests - ap.followers(case)
    submitted, pending, hits = [], [], set()
    for _ in range(2000):
        while len(submitted) < case.requests and len(scheduler._request_states) < case.concurrency:
            i = len(submitted)
            if i >= starters and min(r.num_output_tokens for r in submitted[:starters]) < 4:
                break
            req = request(str(i), prompt=prompts[i], max_tokens=8)
            scheduler.add_request(req)
            submitted.append(req)
        if scheduler.has_requests() and scheduler.should_schedule() and len(pending) < 2:
            step = scheduler.schedule()
            pending.append(step)
            bucket, _ = plan.resolve(step.spans, pages)
            if topic in ap.PIECEWISE_TOPICS:
                from vllm_rlt.worker.ascend_piecewise import prefill_capacity

                size = prefill_capacity(extra[0], step.spans)
                if topic in ap.SPLIT_TOPICS:
                    hit = not bucket and size == case.width
                else:
                    pre = [s for s in step.spans if s.prefill]
                    late = len(pre) < len(step.spans)
                    hit = (
                        not bucket
                        and size is not None
                        and len(pre) == 1
                        and (late == bool(ap.followers(case)))
                    )
                    if case in (ap.PW_TAIL, ap.PW_LATE_TAIL):
                        hit = (
                            hit
                            and pre[0].token_start > 0
                            and pre[0].token_count == 1
                            and size == 128
                        )
                    elif case in (ap.PW_CHUNK, ap.PW_LATE_CHUNK):
                        hit = hit and pre[0].token_start > 0 and pre[0].token_count > 1
            else:
                hit = bucket and (bucket.tokens, bucket.requests, bucket.decodes) == target
            if hit:
                stage = step.op.value
                hits.add(stage + str(step.spans[0].depth) if stage == "core" else stage)
        if pending and (
            len(pending) == 2 or not scheduler.should_schedule() or not pending[0].spans
        ):
            complete(scheduler, pending.pop(0))
        if len(submitted) == case.requests and not pending and not scheduler.has_requests():
            break
    assert len(submitted) == case.requests and all(r.num_output_tokens == 8 for r in submitted)
    # Async lookahead can schedule the new prompt alone at Prelude, then
    # coalesce it with ongoing streams in both Core passes and Coda.
    expected = measure.STAGES[1:] if ap.followers(case) else measure.STAGES
    assert set(expected) <= hits, (key, hits)


def test_capacity_selection_replays_only_observed_prompt_sizes():
    from experiments.glm54_w.capacity_replay import simulate

    shapes = {(ap.W6, 7, q): 1 for q in (10, 14, 15, 18, 144, 158, 399)}
    shapes.update({(ap.W7, 31, q): 1 for q in (36, 47, 802)})
    result = simulate(shapes, (128,), budget=3, alignment=8)
    assert result["reference"]["hits"] == 0
    assert (
        result["v5"]
        == result["greedy"]
        == dict(hits=8, pad_tokens=70, per_case={ap.W6: [6, 7], ap.W7: [2, 3]})
    )
    assert set(result["greedy_layouts"]) == set(ap.capacity.HOT)


@pytest.mark.parametrize("topic", ap.CAPACITY_TOPICS)
def test_switch_on_product_plan_keeps_capture_keys(monkeypatch, topic):
    import torch

    from experiments.glm54_w.ablation_worker import AblationWorker
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.npu_graph import LoopAscendGraphManager

    opts = ap.engine_options(topic, "resident")
    source = NS(
        additional_config=opts["additional_config"],
        scheduler_config=NS(
            max_num_seqs=32, max_num_batched_tokens=2048, enable_chunked_prefill=True
        ),
    )
    runner = NS(
        model_config=NS(max_model_len=4224),
        block_tables=NS(block_sizes=[128]),
        _pending_loop_output=None,
        _loop_states={},
        _draft_states={},
        _loop_input_builder=NS(clear_prepared_batch=lambda: None),
    )
    graphs = LoopAscendGraphManager.__new__(LoopAscendGraphManager)
    runner._loop_cudagraph_manager = graphs
    initial, pages, *extra = capture_plan(source, runner)
    if topic in ap.PIECEWISE_TOPICS:
        graphs.piecewise_sizes, graphs.piecewise_graphs = extra[0], {}
        graphs.full_decode_sizes = tuple(ap.plan.SIZES)
    graphs.prefill_buckets, graphs.prefill_page_sizes = initial, pages
    monkeypatch.setattr(torch, "npu", NS(), raising=False)
    w = AblationWorker()
    w.rank, w.model_runner = 0, runner
    arms = ap.TOPICS[topic].arms
    for arm in (*arms, *reversed(arms)):
        entry = w.w_begin_arm(topic, arm)
        expected = ap.layouts(topic, arm)
        assert entry["allowed"]["layouts"] == [list(r[:3]) for r in expected]
        assert entry["allowed"]["row_padding"] is ap.row_padding(topic, arm)
        assert all(any(b is old for old in initial) for b in graphs.prefill_buckets)
        if topic in ap.BUDGET_TOPICS:
            assert entry["allowed"]["piecewise_scope"] == "mixed_with_tails"
            assert graphs.piecewise_sizes == ap.pw_sizes(topic, arm)
            decode = LoopSpan("d", 32, 1, 0)
            if topic in ap.WINDOW_TOPICS:
                assert set(graphs.sizes) == set(ap.plan.SIZES) | set(ap.pw_sizes(topic, arm))
                for size in (642, 896, 897, 1024, 1025, 1536, 1537, 2048):
                    group = (decode, LoopSpan("p", 100, size - 1, 0, True))
                    expected_size = next((n for n in ap.pw_sizes(topic, arm) if n >= size), None)
                    assert graphs.select_piecewise_prefill(group) == expected_size
                continue
            for size in (1024, 2048):
                group = (decode, LoopSpan("p", 100, size - 1, 0, True))
                assert graphs.select_piecewise_prefill(group) == (
                    size if arm == "wide" or size == 1024 else None
                )
            continue
        if topic == "pw_mix":
            assert entry["allowed"]["piecewise_scope"] == arm
            assert graphs.piecewise_sizes == ap.capture_sizes(topic)
            decode = (LoopSpan("d", 77, 1, 0),)
            suffix = (LoopSpan("p", 2048, 128, 0, True),)
            tail = (LoopSpan("t", 2048, 1, 0, True),)
            assert graphs.select_piecewise_prefill(decode) is None
            assert graphs.select_piecewise_prefill(suffix) == 128
            assert graphs.select_piecewise_prefill(decode + suffix) == (
                None if arm == "prefill" else 256
            )
            for group in (tail, decode + tail):
                assert graphs.select_piecewise_prefill(group) == (
                    128 if arm == "mixed_with_tails" else None
                )
            continue
        if topic in ap.SPLIT_TOPICS:
            enabled = ap.PIECEWISE_MASKS[arm]
            assert graphs.piecewise_sizes == enabled
            for case, widths in ap.SPLIT_PROBES.items():
                spans = tuple(LoopSpan(str(i), 0, n, 0, prefill=True) for i, n in enumerate(widths))
                assert graphs.select_prefill_bucket(spans) is None
                assert graphs.select_piecewise_prefill(spans) == (
                    case.width if case.width in enabled else None
                )
                mixed = (*spans, LoopSpan("decode", 12, 1, 0))
                assert graphs.select_piecewise_prefill(mixed) is None
            continue
        if topic == "pure":
            assert len(initial) == 8 and not any(b.decodes for b in initial)
            assert entry["allowed"]["multi_padding"] is (arm == "padded")
            for case, lengths in ap.pure_plan.PROBES.items():
                spans = tuple(
                    LoopSpan(str(i), 0, n, 0, prefill=True) for i, n in enumerate(lengths)
                )
                bucket = graphs.select_prefill_bucket(spans)
                eligible = arm == "padded" or (arm == "packed" and case in ap.pure_plan.EXACT)
                assert (bucket is not None) is eligible
                if eligible:
                    assert (bucket.tokens, bucket.requests, bucket.decodes) == ap.target_layout(
                        case.key
                    )
                assert graphs.select_prefill_bucket((*spans, LoopSpan("d", 10, 1, 0))) is None
            continue
        for case in ap.capacity.FILL:
            data = ap.batch(case, {n: [[i] * n for i in range(8)] for n in (128, 1024)})
            spans = tuple(LoopSpan(str(i), 0, len(p), 0, prefill=True) for i, p in enumerate(data))
            bucket = graphs.select_prefill_bucket(spans)
            assert (bucket is not None) is (arm == "padded")
        for d, n, _ in ap.capacity.JOINS:
            batch = (
                *(LoopSpan(str(i), 5, 1, 0) for i in range(d)),
                LoopSpan("new", 0, n, 0, prefill=True),
            )
            assert (graphs.select_prefill_bucket(batch) is not None) is (arm in ("mixed", "padded"))


def test_pure_dynamic_capacity_boundaries():
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.input_batch import _matches_prefill_rows

    options = ap.engine_options("pure", "resident")
    cfg = NS(
        additional_config=options["additional_config"],
        scheduler_config=NS(max_num_seqs=32, max_num_batched_tokens=2048),
    )
    runner = NS(model_config=NS(max_model_len=4224), block_tables=NS(block_sizes=[128]))
    buckets, pages, *_ = capture_plan(cfg, runner)
    exact = PrefillPlan(buckets, allow_multi_padding=False)
    dynamic = PrefillPlan(buckets)
    for rows in range(2, 10):
        for n in range(2, 257):
            spans = tuple(LoopSpan(str(i), 0, n, 0, prefill=True) for i in range(rows))
            c, _ = exact.resolve(spans, pages)
            d, reason = dynamic.resolve(spans, pages)
            assert (c is not None) is (rows in (2, 4, 8) and n == 128)
            if c is not None:
                assert d == c and reason == "exact"
            if d is None:
                continue
            live = tuple((str(i), i, 0, n, True) for i in range(rows))
            assert _matches_prefill_rows(d, live)
            extra = d.tokens - rows * n
            assert 0 <= extra <= rows * n
            if reason == "row_padded":
                assert 2 * (d.requests - rows) <= extra <= 128 * (d.requests - rows)
            else:
                assert (n - 1) // 128 == (n + extra - 1) // 128


@pytest.mark.parametrize("rows,width", [(1, 4096), (16, 128), (8, 256), (16, 4096), (32, 4096)])
@pytest.mark.parametrize("topic", ["pw_budget", "p11", "p12"])
def test_live_budget_on_pinned_scheduler(
    rows, width, topic, scheduler_config_factory, monkeypatch, tmp_path
):
    from vllm.v1.core.sched.interface import PauseState

    from experiments.glm54_w.budget_scheduler import (
        BudgetScheduler,
        ProfileWindowScheduler,
        WindowScheduler,
    )

    config, kv = glm_config(topic, scheduler_config_factory, monkeypatch)
    monkeypatch.setenv("W_RUN", str(tmp_path))
    cls = {"p11": WindowScheduler, "p12": ProfileWindowScheduler}.get(topic, BudgetScheduler)
    scheduler = cls(config, kv, None, 128)
    assert scheduler._core_fcfs
    # Reverse back to A to catch a stale per-arm cap or a shrunken queue window.
    specs = ap.WINDOW_ARMS.get(topic, ap.BUDGET_ARMS)
    for i, arm in enumerate((*specs, "baseline")):
        limit = specs[arm].scheduled_tokens
        (tmp_path / arm).mkdir(exist_ok=True)
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
        measure.write(tmp_path / "next_policy.json", {"arm": arm})
        scheduler.set_pause_state(PauseState.UNPAUSED)
        assert scheduler.max_num_batched_tokens == 2048
        assert scheduler.max_num_scheduled_tokens == scheduler.prefill_chunk_size == limit
        assert scheduler.prefill_window == (
            8192 if topic in ap.WINDOW_TOPICS else 2 * limit * scheduler.layout.num_loops
        )
        items = [request(f"{i}-{j}", prompt=[1] * width, max_tokens=3) for j in range(rows)]
        for item in items:
            scheduler.add_request(item)
        with pytest.raises(RuntimeError, match="in-flight"):
            scheduler._switch("baseline")
        pending, chunks, mixed_rows = [], [], []
        for _ in range(4000):
            if scheduler.has_requests() and scheduler.should_schedule() and len(pending) < 2:
                step = scheduler.schedule()
                assert step.total_num_scheduled_tokens <= limit
                pending.append(step)
                if step.spans and step.op.value == "prelude":
                    prompt = sum(s.token_count for s in step.spans if s.prefill)
                    if prompt:
                        chunks.append(prompt)
                        mixed_rows.append(step.total_num_scheduled_tokens - prompt)
            if pending and (
                len(pending) == 2 or not scheduler.should_schedule() or not pending[0].spans
            ):
                complete(scheduler, pending.pop(0))
            if not pending and not scheduler.has_requests():
                break
        assert all(r.num_output_tokens == 3 for r in items)
        assert sum(chunks) == width * rows
        if rows == 1 or width <= 256:
            # Newer upstream schedulers can fit Decode rows alongside the
            # second chunk. Check every occupied slot and the precise remainder.
            remaining = width * rows
            for prompt, decode in zip(chunks, mixed_rows):
                assert prompt == min(remaining, limit - decode)
                remaining -= prompt
            assert remaining == 0
        assert max(scheduler._widths) == limit


def test_p10_upstream_caps_and_decode_admission(scheduler_config_factory, monkeypatch, tmp_path):
    """Run a real four-stage scheduler, including return to the baseline after D."""
    from vllm.v1.core.sched.interface import PauseState

    from experiments.glm54_w.budget_scheduler import AdaptiveScheduler

    config, kv = glm_config("adaptive", scheduler_config_factory, monkeypatch)
    monkeypatch.setenv("W_RUN", str(tmp_path))
    scheduler = AdaptiveScheduler(config, kv, None, 128)
    assert scheduler._core_fcfs
    assert scheduler._prefill_limit.__func__ is LoopAsyncScheduler._prefill_limit

    def switch(arm):
        (tmp_path / arm).mkdir(exist_ok=True)
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
        measure.write(tmp_path / "next_policy.json", {"arm": arm})
        scheduler.set_pause_state(PauseState.UNPAUSED)
        assert scheduler.max_num_batched_tokens == scheduler.max_num_scheduled_tokens == 2048
        assert scheduler.prefill_window == ap.P10_WINDOW
        assert not scheduler._widths and not scheduler._caps

    def drain():
        incoming = []
        for _ in range(3000):
            if scheduler.should_schedule() and len(incoming) < 2:
                pending = scheduler.schedule()
                assert pending.total_num_scheduled_tokens <= 2048
                incoming.append(pending)
            if incoming and (
                len(incoming) == 2 or not scheduler.should_schedule() or not incoming[0].spans
            ):
                complete(scheduler, incoming.pop(0))
            if not scheduler.has_requests() and not incoming:
                return
        pytest.fail("scheduler did not drain")

    for i, (arm, rows, cap) in enumerate(
        (
            ("baseline", 4, 2048),
            ("adaptive1024", 4, 1024),
            ("adaptive512", 4, 512),
            ("adaptive512", 3, 682),
            ("adaptive512", 1, 2048),
            ("occupancy", 4, 2048),
            ("baseline", 4, 2048),
        )
    ):
        switch(arm)
        items = [request(f"p{i}-{j}", prompt=[1] * 4096) for j in range(rows)]
        for item in items:
            scheduler.add_request(item)
        with pytest.raises(RuntimeError, match="in-flight"):
            scheduler._switch("baseline")
        first = scheduler.schedule()
        assert first.op.value == "prelude"
        assert scheduler.prefill_chunk_size == cap
        assert max(s.token_count for s in first.spans) == cap
        assert scheduler._caps == {cap: 1}
        assert scheduler._at_limit == int(cap < 2048)
        complete(scheduler, first)
        drain()
        assert all(r.num_output_tokens == 3 for r in items)

    switch("occupancy")
    streams = [request(f"s{i}", prompt=[1] * 8, max_tokens=16) for i in range(16)]
    for stream in streams:
        scheduler.add_request(stream)
    for _ in range(20):
        complete(scheduler, scheduler.schedule())
        if all(s.num_output_tokens for s in streams):
            break
    assert all(s.num_output_tokens == 1 for s in streams)
    assert scheduler._prefill_capacity() == 1024
    scheduler.add_request(request("late", prompt=[2] * 4096))
    drain()
    assert scheduler._caps[1024] and scheduler._at_limit
    assert all(s.num_output_tokens == 16 for s in streams)
    switch("baseline")
    assert scheduler._prefill_capacity() == ap.P10_WINDOW // scheduler.layout.num_loops


@pytest.mark.parametrize("key", ap.TOPICS["p12"].cases)
@pytest.mark.parametrize("arm", ["wide", "mid_graph"])
def test_p12_trace_span_survives_async_scheduling(
    key, arm, scheduler_config_factory, monkeypatch, tmp_path
):
    """Validate the trigger and its termination on real scheduled spans, without a device."""
    from experiments.glm54_w.budget_scheduler import ProfileWindowScheduler
    from experiments.glm54_w.p12_worker import MAX_GROUPS, shape

    config, kv = glm_config("p12", scheduler_config_factory, monkeypatch)
    monkeypatch.setenv("W_RUN", str(tmp_path))
    scheduler = ProfileWindowScheduler(config, kv, None, 128)
    scheduler._switch(arm)
    case = ap.CASES[key]
    size = ap.P12_ARMS[arm].scheduled_tokens
    split = case == ap.SPLIT_MAX
    widths = (128,) * (size // 128) if split else (size,)
    signature = (0, widths, 0 if key == ap.W4 else len(widths))
    for i in range(case.concurrency):
        scheduler.add_request(
            request(str(i), prompt=[1] * (128 if split else 4096), max_tokens=1 if split else 8)
        )
    pending, stages, target, seen = [], [], None, 0
    while scheduler.has_requests() or pending:
        if scheduler.has_requests() and scheduler.should_schedule() and len(pending) < 2:
            step = scheduler.schedule()
            pending.append(step)
            if step.spans:
                if not target and step.op.value == "prelude" and shape(step.spans) == signature:
                    s = next(s for s in step.spans if s.prefill)
                    target = (s.request_id, s.token_start)
                if target and "coda" not in stages:
                    seen += 1
                    for s in step.spans:
                        if (s.request_id, s.token_start) == target:
                            stages.append(
                                "core" + str(s.depth) if step.op.value == "core" else step.op.value
                            )
                            break
        if pending and (
            len(pending) == 2 or not scheduler.should_schedule() or not pending[0].spans
        ):
            complete(scheduler, pending.pop(0))
        elif not pending:
            break
    assert stages == list(measure.STAGES)
    assert seen <= MAX_GROUPS
