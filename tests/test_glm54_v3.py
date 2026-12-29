"""Two resident sessions, five masks, untimed repeat and compact report contracts."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan, prefill_probe
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as report
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import ablation_worker as worker
from tests.test_glm54_v2 import FakeEngine


def test_sessions_only_change_graph_visibility():
    assert tuple(ap.select("v3")) == ap.V3
    assert sum(len(ap.sessions(t)) for t in ap.V3) == 2
    assert sum(len(ap.sessions(t, True)) for t in ap.V3) == 5
    for topic in ap.V3:
        inventory = ap.layouts(topic, ap.TOPICS[topic].resident_start)
        for arm in (*ap.TOPICS[topic].arms, "resident"):
            opts = ap.engine_options(topic, arm)
            assert opts["scheduler_cls"] == plan.options("rlt_tp8")["scheduler_cls"]
            assert opts["distributed_executor_backend"] == "mp"
            assert opts["gpu_memory_utilization"] == 0.96
            assert "num_gpu_blocks_override" not in opts and "kv_cache_memory_bytes" not in opts
            if arm != "resident":
                assert set(ap.layouts(topic, arm)) <= set(inventory)
    base, wide = (set(ap.layouts("prompt", a)) for a in ("active", "wide"))
    assert wide - base == {(2048, 16, 0, 128)}
    assert ap.cases("prompt", "wide") == ("Packed-C16-N16", ap.W2)
    baseline = set(ap.layouts("overlap", "control"))
    assert all(r[2] for r in set(ap.layouts("overlap", "active")) - baseline)


def test_mask_never_widens_inventory(monkeypatch):
    partial = (NS(tokens=512, requests=4, decodes=0, max_query_len=256),)
    graphs = NS(prefill_buckets=partial)
    runner = NS(
        _pending_loop_output=None,
        _loop_input_builder=NS(clear_prepared_batch=lambda: None),
        _loop_cudagraph_manager=graphs,
        _loop_states={},
        _draft_states={},
    )
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS()))
    w = worker.AblationWorker()
    w.rank, w.model_runner = 0, runner
    for arm in ("control", "active", "wide", "control"):
        row = w.w_begin_arm("prompt", arm)
        assert graphs.prefill_buckets == (() if arm == "control" else partial)
        assert row["allowed"]["limits"] == ([] if arm == "control" else [256])


def test_routes_include_the_real_split_and_reason():
    spans = [NS(prefill=False, token_count=1, depth=1), NS(prefill=True, token_count=127)]
    step = NS(op=NS(value="core"), prefill_bucket=NS(tokens=129), spans=spans)
    counts = Counter()
    worker._prefill_route(step, spans, counts)
    step.prefill_bucket = None
    step.cudagraph_manager = NS(
        prefill_plan=NS(resolve=lambda *_: (None, "row_split")),
        prefill_page_sizes=(128,),
    )
    worker._prefill_route(step, spans, counts)
    assert counts == {"route/core1/128x2d1/padded": 1, "route/core1/128x2d1/row_split": 1}


def test_differences_stop_at_common_prefix():
    a = prefill_probe.choice(7, {7: NS(logprob=-1), 9: NS(logprob=-1.25)})
    b = prefill_probe.choice(9, {9: NS(logprob=-1), 7: NS(logprob=-1.5)})
    diff = prefill_probe.differences([[a, a, b], [a]], [[a, b, a], [a]])
    assert diff == dict(
        n=2, changed=1, first_token=0, first_pos=1, scored=1, mutual_top5=1, smaller_gap_median=0.25
    )
    bare = prefill_probe.choice(9, None)
    assert prefill_probe.differences([[a]], [[bare]])["scored"] == 0
    assert not prefill_probe.optional_failure(ExceptionGroup("fatal", [RuntimeError("engine")]))


def test_repeat_labels_distinguish_unstable_controls_from_cross_drift():
    key = ap.SINGLE[-1].key

    def sample(token, hits):
        return {"rows": [[prefill_probe.choice(token, None)]], "hits": hits}

    a = dict(repeats={key: [sample(1, [0] * 4), sample(2, [0] * 4)]})
    b = dict(repeats={key: [sample(3, [1] * 4), sample(3, [1] * 4)]})
    assert prefill_probe.compare(a, b, key)["status"] == "REPEAT_DRIFT"
    b["repeats"][key][0]["hits"][1] = 0
    assert prefill_probe.compare(a, b, key)["status"] == "TARGET_UNCONFIRMED"
    assert prefill_probe.compare(a, {}, key)["status"] == "MISSING"


def test_host_zip_without_strict_still_rejects_truncation(monkeypatch):
    def legacy_zip(*inputs):
        return zip(*inputs)

    monkeypatch.setattr(prefill_probe, "zip", legacy_zip, raising=False)
    a, b = (prefill_probe.choice(token, None) for token in (1, 2))
    assert prefill_probe.differences([[a]], [[b]])["changed"] == 1
    with pytest.raises(ValueError, match="request counts"):
        prefill_probe.differences([[a]], [[a], [a]])
    with pytest.raises(ValueError, match="probe lengths"):
        prefill_probe.differences([[a]], [[b, b]])


def test_read_only_rebuild_retains_metrics_and_continues(tmp_path):
    root = tmp_path / "source"
    out = tmp_path / "rebuilt"
    source = root / "prompt"
    source.mkdir(parents=True)
    job = dict(cases={ap.W1: dict(median=dict(tok_s=21.2, private="never export"))})
    jobs = {"resident": {"results": {"active": job}, "status": "COLLECTED"}}
    # A malformed optional field forces the diagnostic fallback.
    job["boundaries"] = [None]
    raw = json.dumps(jobs, indent=4)
    (source / "summary.json").write_text(raw)
    (source / "feedback.json").write_text("original")
    (root / "overlap").mkdir()
    (root / "overlap/summary.json").write_text('{"resident":{"status":"STOPPED"}}')
    assert ablate.rebuild(root, ap.V3, out) == 2
    assert (source / "summary.json").read_text() == raw
    assert (source / "feedback.json").read_text() == "original"
    result = json.loads((out / "prompt/feedback.json").read_bytes())
    assert result["status"] == "REVIEW"
    assert result["unpaired"] == {"active": {ap.W1: {"tok_s": 21.2}}}
    assert (
        json.loads((out / "overlap/feedback.json").read_bytes())["session"]["status"] == "STOPPED"
    )


def test_optional_probe_error_does_not_cancel_later_probes(monkeypatch, tmp_path):
    async def observe(*args):
        return {"counts": {}}

    async def wave(engine, case, batch, number, **kwargs):
        if case.key == ap.W1:
            raise ValueError("score unavailable")
        engine.rows.update({i: [[1, None, []]] * case.cap for i in range(case.requests)})
        return {}

    key = ap.SINGLE[0].key
    monkeypatch.setattr(measure, "wave", wave)
    info = dict(cases={ap.W1: {}, key: {}}, warnings=[])
    prompts = {n: [[i] * n for i in range(8)] for n in (128, 1024)}
    asyncio.run(
        prefill_probe.collect(
            None,
            tmp_path,
            dict(topic="prompt", arm="control"),
            prompts,
            info,
            lambda _: None,
            observe,
            run.delta,
        )
    )
    assert len(info["warnings"]) == 1
    assert list(info["repeats"]) == [key]


def test_oversized_histogram_keeps_metrics():
    data = {"metrics": {"ttft50": 123.0}, "routes": {"verbose": "a" * host.FEEDBACK_LIMIT}}
    packet = {"topic": "prompt", "pairs": [{"cases": {ap.W2: {"a": data}}}]}
    output = json.loads(ablate.feedback_text(packet))
    assert "detail" in output
    assert output["pairs"][0]["cases"][ap.W2]["a"] == {"metrics": {"ttft50": 123.0}}


class GraphEngine(FakeEngine):
    """Mock an asynchronous collector. Force different tokens and a missed W2 shape."""

    async def collective_rpc(self, method, args):
        rows = await super().collective_rpc(method, args)
        for row in rows:
            if method == "w_begin_arm":
                shapes = ap.layouts(*args)
                row["allowed"] = dict(
                    layouts=[list(r[:3]) for r in shapes],
                    limits=[r[3] if len(r) > 3 else r[0] - r[2] for r in shapes],
                )
            else:
                row["policy"] = dict(policy="fcfs", prefer_running_core=True)
        return rows

    def record(self, shape, live):
        size, n, d = shape
        select = {r[:3] for r in ap.layouts(self.topic, self.arm)}
        hit = shape in select
        path = ("padded" if size != live else "exact") if hit else "row_split"
        for stage in measure.STAGES:
            self.counts[f"route/{stage}/{live}x{n}d{d}/{path}"] += 1
            if hit:
                self.counts[ap.layout_key(shape) + "/" + stage] += 1
        if hit:
            self.counts[ap.layout_key(shape) + "/live"] += live
            self.counts[ap.layout_key(shape) + "/padding"] += size - live

    async def add_request(self, request_id, prompt, params, data_parallel_rank):
        stream = await super().add_request(request_id, prompt, params, data_parallel_rank)
        if request_id.endswith("-0"):
            key = next(k for k in ap.cases(self.topic, self.arm) if k in request_id)
            if self.topic == "prompt":
                self.record(ap.TARGETS[key], 488 if key == ap.RAGGED.key else ap.TARGETS[key][0])
        return stream

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        n = len(prompt["prompt_token_ids"])
        if self.topic == "overlap":
            assert all(s.n >= 4 for s in self.seeds)
            k = next(k for k in ap.cases(self.topic, self.arm) if k in request_id)
            if int(request_id.rsplit("-", 1)[1]) == len(self.seeds):
                self.record(ap.TARGETS[k], len(self.seeds) + n * ap.followers(ap.CASES[k]))
        elif "W2-" in request_id:
            if request_id.endswith("-0"):
                self.record((2048, 16, 0), 2048)
        else:
            size = next(
                (
                    w
                    for w in (64, 128, 256, 512, 1024)
                    if w >= n and (w - 1) // 128 == (n - 1) // 128
                ),
                n,
            )
            self.record((size, 1, 0), n)
        async for output in super().generate(prompt, params, request_id, data_parallel_rank):
            if params.logprobs:
                token = output.outputs[0].token_ids[0]
                output.outputs[0].logprobs = [{token: NS(logprob=-1.0), 9999: NS(logprob=-1.1)}]
            yield output


@pytest.mark.parametrize("topic", ap.V3)
@pytest.mark.parametrize("waves", [1, 3])
def test_complete_session_and_private_results(monkeypatch, tmp_path, topic, waves):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args, utilization=0.96):
        assert utilization == ap.engine_options(topic, "resident")["gpu_memory_utilization"]
        return dict(sizes=plan.SIZES, utilization=utilization, kv_blocks=832), [59000] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 1024, 4096)}
    dest = tmp_path / topic
    folder = dest / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = GraphEngine(topic, folder)
    spec = dict(topic=topic, arm="resident", waves=waves, sha=ap.PINS[topic])
    info = dict(**spec, corpus=dict(rows=256), warnings=[], engine_loads=1, release="PASS", exit=0)
    asyncio.run(
        asyncio.wait_for(
            run.resident_suite(engine, folder, spec, prompts, info, lambda stage: None), timeout=30
        )
    )
    assert not engine.paused and not info["warnings"]
    ablate.save(dest, {"resident": info})
    raw = (dest / "feedback.json").read_bytes()
    assert len(raw) < host.FEEDBACK_LIMIT
    assert b'"rows":' not in raw and b'"logprobs":' not in raw
    result = json.loads(raw)
    assert all(arm["waves"] == waves for arm in result["arms"].values())
    assert all(arm["runtime"]["utilization"] == 0.96 for arm in result["arms"].values())
    assert len(result["pairs"]) == len(ap.TOPICS[topic].arms) - 1
    for pair in result["pairs"]:
        for key, point in pair["cases"].items():
            assert len(point["a"]["target_hits"]) == len(point["b"]["target_hits"]) == waves
            if key == ap.W2 and pair["b"] == "active":
                assert point["notes"] == ["no_small_graph_hit"]
                continue
            assert point["status"] == "MATCHED", (key, point["notes"])
            assert point["same_first"] and not point["same_outputs"]
            if key != ap.W2:
                repeats = point["repeats"]
                assert repeats["status"] == "CROSS_DRIFT"
                assert repeats["ab"]["first_pos"] == 1
            if topic == "overlap":
                incoming = ap.followers(ap.CASES[key])
                assert all(len(r) == incoming for r in point["b"]["arrivals_ms"])
                gaps = point["b"]["stream_gaps"]
                assert all(w["gaps"] == (ap.CASES[key].requests - incoming) * 31 for w in gaps)
    if topic == "prompt":
        assert len(result["pairs"][0]["boundary_output_matches"]) == len(ap.BOUNDS[topic])
        assert set(result["pairs"][1]["cases"]) == {ap.W2, "Packed-C16-N16"}
        # One truncated optional probe cannot erase any performance result.
        info["results"]["active"]["repeats"][ap.W1][0]["rows"][0].pop()
        rebuilt = report.summarize(topic, {"resident": info})
        row = rebuilt["pairs"][0]["cases"][ap.W1]
        assert row["repeats"]["status"] == "REVIEW"
        assert row["ratios"] == result["pairs"][0]["cases"][ap.W1]["ratios"]
        assert rebuilt["pairs"][1] == result["pairs"][1]
        # Verify a partial target can still be reported without losing later points.
        active = info["results"]["active"]
        active["cases"][ap.W1]["counts"]["prefill/128x1d0/core0"] = 0
        assert report.verify(active, ap.W1) == "partial_target"


@pytest.mark.parametrize(
    "topic,prefill",
    [
        ("prompt", 36),
        ("overlap", 48),
        ("piecewise", 32),
        ("pw_mix", 32),
        ("pw_budget", 32),
        ("adaptive", 32),
    ],
)
def test_capture_evidence_and_pressure(tmp_path, monkeypatch, topic, prefill):
    from experiments.glm54_w import v3_memory as mem

    monkeypatch.setenv("W_RUN", str(tmp_path))
    npu = NS()
    monkeypatch.setitem(sys.modules, "torch", NS(npu=npu))
    npu.mem_get_info = lambda rank: ((npu.free - rank) * mem.MIB, 60000 * mem.MIB)
    npu.memory_stats = lambda: {"num_alloc_retries": 0, "num_ooms": 0}

    def capture_stages(runner, plan, stages, bucket, hidden, breakable=False):
        if breakable:
            npu.free -= 10

    def capture(*, profile_only=False):
        if topic in ap.PIECEWISE_TOPICS:
            for width in reversed(ap.capture_sizes(topic)):
                graphs._capture_stages(None, None, None, NS(tokens=width), None, True)
        npu.free = 700
        return 350 * mem.MIB

    for rank in range(8):
        w = mem.MemoryWorker()
        w.rank = w.device = rank
        graphs = NS(stage_graphs=range(24), prefill_graphs=range(prefill))
        if topic in ap.PIECEWISE_TOPICS:
            graphs._capture_stages = capture_stages
            graphs.piecewise_graphs = [
                (NS(value=op), int(depth), int(width))
                for op, depth, width in (key.split("/") for key in ap.piecewise_inventory(topic))
            ]
        w.model_runner = NS(capture_model=capture, _loop_cudagraph_manager=graphs)
        w.init_worker_extension()
        npu.free = 1800
        w.model_runner.capture_model(profile_only=True)
        npu.free = 1050
        assert w.model_runner.capture_model() == 350 * mem.MIB
        mem.record(w, "replay")
        assert len(mem.rank_records(tmp_path / f"memory-rank{rank}.jsonl")) == (
            3 + 2 * len(ap.capture_sizes(topic)) if topic in ap.PIECEWISE_TOPICS else 3
        )
    job = dict(topic=topic, arm="resident", exit=0, release="PASS", sampled_peak_mib=[65000] * 8)
    result = mem.summarize(tmp_path, job)
    assert result["status"] == "NO_OOM_OBSERVED" and result["verified_ranks"] == 8
    assert result["sampled_board_min"]["free_mib"] == 536
    assert result["sampled_device_min"]["free_mib"] == 693
    assert result["graph_mib"] == [350] * 8
    if topic in ap.PIECEWISE_TOPICS:
        widths = ap.capture_sizes(topic)
        assert result["expected_piecewise_stages"] == 4 * len(widths)
        assert set(result["pw_capture_free_mib"]) == set(map(str, widths))
        assert graphs._capture_stages is capture_stages
        assert result["pw_capture_free_mib"][str(max(widths))]["before_min"] == 1043
        assert result["pw_capture_free_mib"][str(max(widths))]["after_min"] == 1033
        assert result["pw_capture_free_mib"]["128"]["after_min"] == 1043 - 10 * len(widths)
        # The same number of entries cannot mask a missing stage or wrong width.
        graphs.piecewise_graphs[-1] = graphs.piecewise_graphs[0]
        mem.record(w, "captured")
        partial = mem.summarize(tmp_path, job)
        assert partial["status"] == "REVIEW" and partial["verified_ranks"] == 7
    npu.memory_stats = lambda: {"num_alloc_retries": 1}
    mem.record(w, "replay")
    assert mem.summarize(tmp_path, job)["status"] == "ALLOC_RETRY"


def test_capture_oom_survives_failed_engine(tmp_path, monkeypatch):
    from experiments.glm54_w import v3_memory as mem

    def fail():
        raise RuntimeError("NPU out of memory")

    monkeypatch.setenv("W_RUN", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(mem_get_info=lambda _: (80, 100))))
    worker = mem.MemoryWorker()
    worker.model_runner = NS(capture_model=fail)
    worker.device = worker.rank = 3
    worker.init_worker_extension()
    with pytest.raises(RuntimeError, match="out of memory"):
        worker.model_runner.capture_model()
    job = dict(topic="prompt", arm="resident", exit=1)
    assert mem.summarize(tmp_path, job)["status"] == "REVIEW"
    (tmp_path / "engine.log").write_text("RuntimeError: NPU out of memory")
    job["hbm"] = mem.summarize(tmp_path, job)
    result = report.summarize("prompt", {"resident": job})["session"]["hbm"]
    assert result["status"] == "OOM"
    assert result["unfinished_capture_ranks"] == [3]
