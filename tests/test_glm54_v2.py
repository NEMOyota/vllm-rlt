"""Offline checks for the three resident Ascend experiments."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as report
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import ablation_worker as worker
from experiments.glm54_w.arrivals import arrivals


def test_v2_is_separate_and_resident():
    topics = ap.select("v2")
    assert topics == ["batch", "mixed", "stream"]
    assert sum(len(ap.sessions(t)) for t in topics) == 3
    assert sum(len(ap.sessions(t, True)) for t in topics) == 8
    assert set(topics).isdisjoint(ap.P0)
    batch = ap.engine_options("batch", "resident")["additional_config"]
    assert batch["rlt_ascend_prefill_buckets"] == [512, 1024]
    assert batch["rlt_ascend_prefill_layouts"] == [[512, 4, 0], [1024, 8, 0], [2048, 16, 0]]
    mixed = ap.engine_options("mixed", "resident")["additional_config"]
    assert mixed["rlt_ascend_prefill_layouts"] == [[129, 2, 1], [132, 5, 4], [136, 9, 8]]
    assert ap.engine_options("mixed", "control")["additional_config"] == {
        "rlt_ascend_prefill_buckets": [128]
    }
    assert mixed["rlt_ascend_prefill_buckets"] == [128]
    for name in topics:
        assert len(set(ap.describe(name)["pins"].values())) == 1


def test_masks_preserve_only_the_negotiated_layouts(monkeypatch):
    layouts = (NS(tokens=128, requests=1, decodes=0), NS(tokens=129, requests=2, decodes=1))
    graphs = NS(prefill_buckets=layouts)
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
    assert w.w_begin_arm("mixed", "control")["allowed"] == {"layouts": [[128, 1, 0]]}
    assert graphs.prefill_buckets == layouts[:1]
    assert w.w_begin_arm("mixed", "active")["allowed"] == {"layouts": [[128, 1, 0], [129, 2, 1]]}
    assert graphs.prefill_buckets is layouts


def test_mixed_counts_and_partial_replay():
    def stats(prefill):
        assert prefill
        return [
            dict(
                op=op,
                depth=d,
                size=129,
                requests=2,
                decodes=1,
                replays=3,
                live_rows=387,
                padding_rows=0,
            )
            for op, d in (("prelude", 0), ("core", 0), ("core", 1), ("coda", 0))
        ]

    counts = worker._graph_counts(NS(stage_graphs={}, stage_replay_stats=stats), "mixed")
    key = ap.OVERLAP[0].key
    job = dict(topic="mixed", arm="active", cases={key: dict(counts=counts)})
    assert report.verify(job, key) is None
    assert counts["prefill/129x2d1/live"] == 387
    del counts["prefill/129x2d1/prelude"]
    counts["prefill/128x1d0/prelude"] = 3
    assert report.verify(job, key) is None
    del counts["prefill/129x2d1/core1"]
    assert report.verify(job, key) == "target_stage_missing"
    assert report.verify(dict(job, arm="control"), key) == "unexpected_prefill_replay"
    counts.clear()
    counts["prefill/128x1d0/prelude"] = 3
    assert report.verify(job, key) == "no_mixed_replay"
    assert report.verify(dict(job, arm="control"), key) is None


def test_boundary_requires_actual_counts():
    counts = {f"prefill/512x1d0/{s}": 1 for s in measure.STAGES}
    counts.update({"prefill/512x1d0/live": 511, "prefill/512x1d0/padding": 1})
    assert run.dispatch("batch", "active", 511, counts)
    assert not run.dispatch("batch", "control", 511, counts)
    assert not run.dispatch("batch", "active", 512, counts)
    assert run.dispatch("batch", "active", 513, {})
    assert run.dispatch("batch", "active", 384, {})
    assert not run.dispatch("batch", "active", 385, {})


def test_coalesced_tokens_do_not_invent_itl():
    sample = run.Sample(None)
    sample.gaps = [1.0, 2.0, 3.0, 4.0, 1001.0]
    assert sample.intervals()["itl_ms"]["p50"] == 3.0
    assert sample.intervals()["itl_ms"]["over_1000"] == 1
    sample.coalesced = 1
    assert "itl_ms" not in sample.intervals()
    assert sample.intervals()["event_gap_ms"]["max"] == 1001.0


class Collector:
    def __init__(self, engine, request_id, params):
        self.engine = engine
        self.request_id = request_id
        self.params = params
        self.n = 0

    def get_nowait(self):
        return None

    async def get(self):
        while self.engine.paused:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.n += 1
        return self.engine.output(self.n, self.params)


class FakeEngine:
    """Expose the same queue API as AsyncLLM and exercise the complete report path."""

    def __init__(self, topic, folder):
        self.topic = topic
        self.folder = folder
        self.paused = False
        self.arm = None
        self.seeds = []
        self.counts = Counter()
        self.released = []

    def policy(self):
        if self.topic == "stream" and self.arm:
            limited = self.arm in ("limited", "combined")
            flag = self.arm != "control"
            measure.write(
                self.folder / self.arm / "policy.json",
                dict(
                    prefer_running_core=flag,
                    core_fcfs=flag,
                    limit=1024 if limited else None,
                    combine=self.arm == "combined",
                    budget_hits=self.counts["limited"],
                    fused_steps=self.counts["combined"],
                ),
            )

    async def pause_generation(self, mode, clear_cache):
        assert not self.paused and not clear_cache
        self.paused = mode
        self.seeds = []
        self.policy()

    async def resume_generation(self):
        assert self.paused
        if self.paused == "keep":
            self.released.append(len(self.seeds))
        self.paused = False
        self.policy()

    async def collective_rpc(self, method, args):
        if method == "w_begin_arm":
            assert self.paused == "wait"
            self.arm = args[1]
            return [
                dict(
                    rank=i,
                    pid=100 + i,
                    arm=self.arm,
                    allowed={},
                    residual_states=0,
                    peak_reset=True,
                )
                for i in range(8)
            ]
        assert method == "w_observe" and not self.paused
        return [dict(rank=i, counts=dict(self.counts)) for i in range(8)]

    def output(self, n, params):
        done = n == params.max_tokens
        # Deliberate late divergence must leave subsequent cases runnable.
        token = ap.TOPICS[self.topic].arms.index(self.arm) if n > 1 else 0
        choice = NS(token_ids=[token], finish_reason="length" if done else None)
        return NS(outputs=[choice], finished=done, metrics=NS(num_preemptions=0))

    def hit(self, shape, live):
        if self.arm != "active":
            return
        key = ap.layout_key(shape)
        for s in measure.STAGES:
            self.counts[key + "/" + s] += 1
        self.counts[key + "/live"] += live
        self.counts[key + "/padding"] += shape[0] - live

    def decode(self):
        for s in measure.STAGES:
            self.counts["decode/" + s] += 1

    async def add_request(self, request_id, prompt, params, data_parallel_rank):
        assert self.paused == "keep" and data_parallel_rank is None
        stream = Collector(self, request_id, params)
        self.seeds.append(stream)
        if params.max_tokens > 1:
            self.decode()
        if self.topic == "batch" and request_id.endswith("-0"):
            ragged = "Ragged" in request_id
            n = 4 if ragged or "Packed-C4" in request_id else 8
            self.hit((128 * n, n, 0), 488 if ragged else 128 * n)
        return stream

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        assert not self.paused
        n = len(prompt["prompt_token_ids"])
        self.decode()
        if self.topic == "batch":
            if "W2-" in request_id:
                self.hit((2048, 16, 0), 2048)
            elif 384 < n <= 512 or 896 < n <= 1024:
                self.hit((512 if n <= 512 else 1024, 1, 0), n)
        if self.topic == "mixed":
            assert all(4 <= s.n < params.max_tokens for s in self.seeds)
            d = len(self.seeds)
            self.hit((128 + d, d + 1, d), 128 + d)
        if self.arm in ("limited", "combined"):
            self.counts["limited"] += 1
        if self.arm == "combined":
            self.counts["combined"] += 1
        for i in range(1, params.max_tokens + 1):
            yield self.output(i, params)


@pytest.mark.parametrize("topic", ap.select("v2"))
def test_whole_v2_session(monkeypatch, tmp_path, topic):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args, utilization=0.96):
        assert utilization == (0.96 if topic == "stream" else 0.93)
        return dict(sizes=plan.SIZES, utilization=utilization, kv_blocks=1039), [59000] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 1024, 4096)}
    dest = tmp_path / topic
    folder = dest / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = FakeEngine(topic, folder)
    spec = dict(topic=topic, arm="resident", waves=3, sha=ap.PINS[topic])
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
    result = json.loads(raw)
    assert len(result["pairs"]) == len(ap.TOPICS[topic].arms) - 1
    for pair in result["pairs"]:
        for point in pair["cases"].values():
            assert point["status"] == "MATCHED", point["notes"]
            assert point["same_first"] and not point["same_outputs"]
            assert len(point["b"]["intervals"]) == 3
            assert "itl_ms" in point["b"]["intervals"][0]
            if topic == "mixed":
                assert len(point["b"]["new_ttft_ms"]) == 3
    if topic == "batch":
        assert set(engine.released) == {4, 8}
    if topic == "mixed":
        assert set(engine.released) == {1, 4, 8}


def test_arrival_error_unpauses(tmp_path):
    engine = FakeEngine("mixed", tmp_path)

    async def fail():
        async with arrivals(engine, ap.OVERLAP[0]):
            assert engine.paused == "keep"
            raise RuntimeError("fixture")

    with pytest.raises(RuntimeError, match="fixture"):
        asyncio.run(fail())
    assert not engine.paused
