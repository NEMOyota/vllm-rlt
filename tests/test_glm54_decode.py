"""One hardware-free session and independent checks on decode-only accounting."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, decode_plan, decode_worker, host, measure, plan, v3_memory
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_run as run
from tests.test_glm54_v2 import FakeEngine


def test_one_inventory_and_minimum_padding():
    assert ap.sessions("decode") == {"resident": ("A", "B", "C")}
    with pytest.raises(ValueError):
        ap.sessions("decode", True)
    opts = ap.engine_options("decode", "resident")
    assert opts["gpu_memory_utilization"] == 0.96 and "num_gpu_blocks_override" not in opts
    assert opts["scheduler_cls"] == plan.options("rlt_tp8")["scheduler_cls"]
    assert len(ap.DECODE_POOL) == 12
    assert all(ap.engine_options("decode", k) == opts for k in "ABC")
    assert decode_plan.calibrate({8: 1, 32: 5})["sizes"] == plan.SIZES
    result = decode_plan.calibrate({10: 100, 20: 30, 24: 90, 28: 5, 32: 1})
    assert result["sizes"] == [1, 10, 20, 24, 28, 32]
    assert result["predicted_padding"]["C"] == 0
    for hist in ({}, {33: 1}, {1: -1}):
        with pytest.raises(ValueError):
            decode_plan.calibrate(hist)


def test_live_vs_padded_vs_eager():
    stats = Counter()
    wrapped = decode_worker.observe_groups(lambda step: 42, stats)

    def observe(n, mode, selected=None, prefill=False):
        rows = [NS(depth=1, prefill=False, token_count=1) for _ in range(n)]
        rows[-1].prefill = prefill
        step = NS(
            op=NS(value="core"),
            spans=rows,
            cudagraph_mode_override=NS(name=mode),
            num_tokens_after_padding=selected,
        )
        assert wrapped(step) == 42

    observe(5, "FULL", 8)
    observe(8, "FULL")
    observe(13, "NONE")
    observe(8, "NONE", prefill=True)
    observe(1, "NONE", prefill=True)
    assert decode_plan.statistics(stats, plan.SIZES) is None
    stats.update({"decode/core1": 2, "bucket/core1/8": 2})
    d = decode_plan.statistics(stats, plan.SIZES)
    assert d["padding_fraction"] == 3 / 16 and d["live_rows"] == 13
    assert d["eager_widths"] == {13: 1} and d["excluded_prefill_mixed"] == 2
    assert d["widths"] == {5: 1, 8: 1, 13: 1} and d["buckets"] == {8: 2}
    assert d["stage_replays"] == [0, 0, 2, 0]
    assert d["exact"] == d["padded"] == d["eager"] == 1
    stats["bucket/core1/8"] += 1
    assert decode_plan.statistics(stats, plan.SIZES) is None


def test_mask_switch_preserves_physical_inventory(monkeypatch):
    import torch

    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    ops = [("prelude", 0), ("core", 0), ("core", 1), ("coda", 0)]
    entries = {(NSOp(s), d, n): NS(replays=0) for s, d in ops for n in ap.DECODE_POOL}
    graphs = NS(stage_graphs=entries, full_decode_sizes=ap.DECODE_POOL)
    worker = decode_worker.DecodeWorker()
    worker.rank = 0
    worker.model_runner = NS(
        _loop_cudagraph_manager=graphs,
        _pending_loop_output=None,
        _loop_states={},
        _draft_states={},
        _loop_input_builder=NS(clear_prepared_batch=lambda: None),
        _execute_loop_group=lambda step: 0,
        get_model=lambda: NS(model=None),
    )
    for arm, sizes in zip("ABC", (plan.SIZES, ap.DECODE_WIDE, [1, 6, 10, 16, 20, 32])):
        selected = worker.w_begin_arm("decode", arm, sizes)["allowed"]
        assert selected["sizes"] == list(sizes)
        assert graphs.stage_graphs is entries and len(entries) == 48
        assert graphs.full_decode_sizes == tuple(sizes) and graphs.sizes == frozenset(sizes)
        assert worker.w_observe("decode", False)["counts"]["bucket/core1/20"] == 0
    with pytest.raises(RuntimeError):
        worker.w_begin_arm("decode", "C", [1, 22, 32])
    entries.popitem()
    with pytest.raises(RuntimeError):
        worker.w_begin_arm("decode", "B", ap.DECODE_WIDE)


class NSOp:
    def __init__(self, name):
        self.value = name


class Engine(FakeEngine):
    missing_train = False

    async def collective_rpc(self, method, args):
        rows = await super().collective_rpc(method, args)
        if method == "w_begin_arm":
            self.sizes = args[2]
            for row in rows:
                row["allowed"] = dict(pool=list(ap.DECODE_POOL), sizes=self.sizes, graphs=48)
        return rows

    def decode(self):
        width = 12
        bucket = next(n for n in self.sizes if n >= width)
        for s in measure.STAGES:
            self.counts[f"decode/{s}"] += 1
            self.counts[f"width/{s}/{width}/{bucket}"] += 1
            self.counts[f"bucket/{s}/{bucket}"] += 1

    async def add_request(self, request_id, prompt, params, data_parallel_rank):
        if self.missing_train and "Calibrate" in request_id:
            self.counts["observer_gap"] += 1
        return await super().add_request(request_id, prompt, params, data_parallel_rank)


@pytest.mark.parametrize("corpus,missing", [(False, False), (True, False), (False, True)])
def test_decode_end_to_end(tmp_path, monkeypatch, corpus, missing):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )
    path = tmp_path / "corpus.json"
    if corpus:
        path.touch()
        monkeypatch.setattr(
            measure,
            "read_sharegpt",
            lambda *a: [
                {"conversations": [{"from": "human", "value": str(i)}]} for i in range(256)
            ],
        )
    prompts, meta = run.prepare_prompts(NS(encode=lambda s, **kw: list(s.encode())), path, "decode")
    assert len(prompts["calibration"]) == 32
    assert not set(map(tuple, prompts["calibration"])) & set(map(tuple, prompts[64]))
    dest = tmp_path / "decode"
    folder = dest / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = Engine("decode", folder)
    engine.missing_train = missing

    async def inventory(*args, utilization=0.96):
        return dict(
            sizes=engine.sizes,
            topology=[8, 8, 1],
            async_scheduling=True,
            mode="FULL_DECODE_ONLY",
            utilization=utilization,
            kv_blocks=1039,
            kv_tokens=65503,
        ), [59000] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    spec = dict(topic="decode", arm="resident", waves=1, sha=ap.PINS["decode"])
    info = dict(
        **spec,
        corpus=meta,
        warnings=[],
        engine_loads=1,
        release="PASS",
        exit=0,
        sampled_peak_mib=[64000] * 8,
    )
    asyncio.run(run.resident_suite(engine, folder, spec, prompts, info, lambda phase: None))
    info["hbm"] = v3_memory.summarize(folder, info)
    assert info["hbm"]["expected_decode_prefill"] == [48, 0]
    ablate.save(dest, {"resident": info})
    raw = (dest / "feedback.json").read_bytes()
    result = json.loads(raw)
    assert len(raw) < host.FEEDBACK_LIMIT
    assert result["status"] == ("REVIEW" if missing else "COLLECTED")
    assert len(result["pairs"]) == 3 and result["order"] == list("ABC")
    for arm in "ABC":
        data = result["arms"][arm]["cases"]
        assert (data[ap.W7].get("status") == "NOT_RUN") != corpus
        assert data[ap.DECODE_VAR.key]["tokens"] == [sum(ap.DECODE_VAR.lengths)]
        assert data[ap.W2]["decode"]["widths"] == {"12": 64 * 4}
        assert data[ap.W2]["decode"]["padding_fraction"] == (
            0.25 if arm == "A" or (arm == "C" and missing) else 0
        )
        assert len(list((folder / arm).glob("*-wave1.json"))) == (6 if corpus else 5)
        assert not list((folder / arm).glob("*-wave2.json"))
    ab = result["pairs"][0]["cases"][ap.W2]
    assert ab["status"] == "MATCHED" and not ab["same_outputs"]
    if missing:
        assert result["pairs"][1]["cases"][ap.W2]["status"] == "DIAGNOSTIC"
    assert ablate.rebuild(tmp_path, ["decode"], tmp_path / "rebuilt") == (2 if missing else 0)


def test_rank_mask_mismatch_must_stop_before_replay(tmp_path):
    class Partial(Engine):
        async def collective_rpc(self, method, args):
            rows = await super().collective_rpc(method, args)
            rows[7]["allowed"]["sizes"] = [1, 32]
            return rows

    engine = Partial("decode", tmp_path)
    job = dict(topic="decode", arm="A", sizes=plan.SIZES)
    with pytest.raises(RuntimeError, match="inconsistent_tp_switch"):
        asyncio.run(run.begin_arm(engine, tmp_path, tmp_path, job))
    assert engine.paused == "wait"


def test_handoff_keeps_widths_and_eager_count(monkeypatch):
    point = dict(
        decode={"widths": {5: 4}, "eager": 1, "eager_widths": dict.fromkeys(range(1, 33), 1)}
    )
    data = dict(topic="decode", arms={"A": {"cases": {"test": point}}})
    monkeypatch.setattr(host, "FEEDBACK_LIMIT", 233)
    summary = json.loads(ablate.feedback_text(data))
    assert summary["arms"]["A"]["cases"]["test"]["decode"] == {"widths": {"5": 4}, "eager": 1}
