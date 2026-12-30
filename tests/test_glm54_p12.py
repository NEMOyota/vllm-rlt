"""CPU transport, dispatch evidence, profiler lifecycle and TP8 export tests."""

import asyncio
import json
import sys
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import (
    ablate,
    host,
    measure,
    p12_report,
    p12_run,
    p12_worker,
    plan,
    profile_host,
    v71_report,
)
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_run as run
from tests.test_glm54_p11 import WindowEngine


def test_plan_and_fixed_inputs(tmp_path):
    assert ap.sessions("p12") == {"resident": tuple(ap.P12_ARMS)}
    with pytest.raises(ValueError):
        ap.sessions("p12", isolated=True)
    opts = ap.engine_options("p12", "resident")
    assert opts["gpu_memory_utilization"] == 0.96 and opts["async_scheduling"]
    assert {"kv_cache_memory_bytes", "num_gpu_blocks_override"}.isdisjoint(opts)
    assert opts["scheduler_cls"].endswith(".ProfileWindowScheduler")
    assert opts["worker_extension_cls"].endswith(".WindowTraceWorker")
    assert opts["additional_config"]["rlt_ascend_piecewise_sizes"] == [
        128,
        256,
        512,
        1024,
        1536,
        2048,
    ]
    for (left, right), width in zip(ap.P12_PAIRS, (2048, 1536)):
        assert ap.engine_options("p12", left) == ap.engine_options("p12", right) == opts
        assert ap.pw_sizes("p12", right) == (*ap.pw_sizes("p12", left), width)
        assert all(ap.P12_ARMS[a].scheduled_tokens == width for a in (left, right))
        assert ap.revision("p12", left) == ap.revision("p12", right) == ap.P11_PIN
    tokenizer = NS(encode=lambda text, **kw: list(range(len(text))))
    prompts, info = run.prepare_prompts(tokenizer, tmp_path / "absent", "p12")
    assert info["source"] == "synthetic_fixed"
    for key in ap.TOPICS["p12"].cases:
        case = ap.CASES[key]
        n = 128 if case == ap.SPLIT_MAX else 4096
        assert list(map(len, ap.batch(case, prompts))) == [n] * case.requests


class ProfileEngine(WindowEngine):
    label = None

    def shape(self, target, queries, decodes=0):
        assert queries == [128] * 16
        for i in range(0, len(queries), self.limit // 128):
            q = queries[i : i + self.limit // 128]
            size = sum(q)
            self.widths[size] += 4
            hit = size in ap.pw_sizes(self.topic, self.arm)
            bucket = f"{size}xPW" if hit else "-"
            path = "piecewise" if hit else "row_split"
            for stage in measure.STAGES:
                name = f"shape/{stage}/{path}/0/{','.join(map(str, q))}/{len(q)}/{bucket}"
                self.counts[name] += 1
                if hit:
                    self.counts[f"prefill/{bucket}/{stage}"] += 1
            if hit:
                self.counts[f"prefill/{bucket}/live"] += size

    async def collective_rpc(self, method, args):
        if method == "w_p12_arm":
            assert self.label is None and not self.paused
            self.label, self.signature = args
            assert (self.folder / "benchmark.json").exists()
            assert len(list(self.folder.glob("*/*-wave1.json"))) == 12
            return list(range(8))
        if method == "w_p12_finish":
            rows = []
            mode = f"{self.limit}xPW" if self.arm in ("wide", "mid_graph") else "eager"
            _, q, fresh = self.signature
            for rank in range(8):
                path = (
                    self.folder
                    / "traces"
                    / f"{self.label}_r{rank}_ops"
                    / "r_ascend_pt/ASCEND_PROFILER_OUTPUT"
                )
                path.mkdir(parents=True)
                (path / "kernel_details.csv").write_text(
                    "Type,Start Time(us),Duration(us)\nMatMul,0,1000\n"
                    "HcomAllReduce,500,900\nMixedQuantSparseFlashMlaGlm,1700,300\n"
                )
                rows.append(
                    dict(
                        rank=rank,
                        gaps=[],
                        stages=[
                            dict(
                                stage=s,
                                host_ms=2.3,
                                stream_ms=5.1 + rank,
                                target=True,
                                route=mode,
                                spans=[(True, 0 if fresh else self.limit, n) for n in q],
                            )
                            for s in measure.STAGES
                        ],
                    )
                )
            self.label = None
            return rows
        return await super().collective_rpc(method, args)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )
    monkeypatch.setattr(p12_run, "RESERVE_GIB", 0)
    monkeypatch.setattr(v71_report, "RESERVE_GIB", 0)

    async def inventory(*args, **kwargs):
        return dict(
            sizes=plan.SIZES,
            utilization=0.96,
            kv_blocks=1039,
            kv_tokens=65503,
            async_scheduling=True,
        ), [59600] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    root = tmp_path / "p12/resident"
    folder = root / "run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = ProfileEngine("p12", folder)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 4096)}
    job = dict(topic="p12", arm="resident", waves=1, sha=ap.P11_PIN)
    session = dict(**job, corpus={"source": "synthetic_fixed"}, warnings=[], engine_loads=1)
    asyncio.run(run.resident_suite(engine, folder, job, prompts, session, lambda _: None))
    assert not session["warnings"] and not engine.paused
    assert len(list(folder.glob("*/*-wave1.json"))) == 12
    assert not list(folder.glob("*/*-wave2.json"))
    # Equalize noisy synthetic clocks. Force regressions only in specific tests.
    for arm in session["results"].values():
        for case in arm["cases"].values():
            case["median"].update(tok_s=100, ttft50=500)
    return root, engine, job, prompts, session


def profile(bench):
    root, engine, job, prompts, session = bench
    measure.write(engine.folder / "benchmark.json", session)
    asyncio.run(p12_run.profile_suite(engine, engine.folder, job, prompts))
    assert not engine.paused and engine.label is None
    session.update(release="PASS", exit=0, status="COLLECTED")
    ablate.save(root.parent, {"resident": session})
    return host.progress(engine.folder / "profile")


def test_no_decline_never_opens_profiler(bench):
    root, engine, _, _, session = bench
    session["results"]["wide"]["cases"][ap.W4]["median"]["tok_s"] = 95
    progress = profile(bench)
    assert all(x["status"] == "NOT_REPRODUCED" for x in progress["gates"]), progress["gates"]
    assert not progress["captures"] and not (engine.folder / "traces").exists()
    assert p12_report.export("mock", root, session) == "NOT_REPRODUCED"


def test_gate_rejects_unmatched_work_without_losing_other_points(bench):
    root, _, _, _, session = bench
    a = session["results"]["wide"]["cases"]
    a[ap.W4]["work"] = ["different"]
    a[ap.REFILL]["waves"][0]["preemptions"] = 1
    a[ap.SPLIT_MAX.key]["median"]["ttft50"] = 600
    b = session["results"]["mid_graph"]["cases"]
    b[ap.W4]["median"]["tok_s"] = 80
    b[ap.REFILL]["counts"] = {}
    gates = p12_run.select(session)
    assert [g["status"] for g in gates] == [
        "TRIGGERED",
        "REVIEW",
        "REVIEW",
        "NOT_REPRODUCED",
        "REVIEW",
        "TRIGGERED",
    ]
    assert "preemptions" in gates[1]["gaps"] and "unequal_output_work" in gates[2]["gaps"]
    assert gates[0]["signature"] == (0, (128,) * 16, 16)
    assert gates[-1]["signature"] == (0, (1536,), 0)


@pytest.mark.parametrize("fail", [True, False])
def test_paired_short_windows_and_all_eight_exports(bench, monkeypatch, fail):
    root, engine, _, _, session = bench
    for arm in ("wide", "mid_graph"):
        for x in session["results"][arm]["cases"].values():
            x["median"]["tok_s"] = 80
    progress = profile(bench)
    assert len(progress["captures"]) == 12, progress["gates"]
    for label, w in progress["captures"].items():
        assert w["route_verified"], (label, w["gaps"])
        assert w["requests"] == ap.CASES[w["case"]].concurrency
    exported = []

    def export_one(cid, folder, label):
        exported.append(label)
        if fail and label == "p12_baseline_W3_r6_ops":
            raise ValueError("single malformed trace")
        return dict(status="EXPORTED", trace_bytes=111)

    monkeypatch.setattr(profile_host, "export_one", export_one)
    expected = "REVIEW" if fail else "EXPORTED"
    assert p12_report.export("mock", root, session) == expected
    assert len(set(exported)) == 96
    raw = (root.parent / "profile.json").read_bytes()
    feedback = (root.parent / "feedback.json").read_bytes()
    assert len(raw) < host.FEEDBACK_LIMIT and len(raw) + len(feedback) < 50000
    assert json.loads(feedback)["status"] == "COLLECTED"
    result = json.loads(raw)
    assert all(g["same_window_work"] for g in result["screens"])
    windows = result["windows"]
    assert sum(w["status"] == "EXPORTED" for w in windows.values()) == 12 - int(fail)
    assert windows["p12_mid_W4"]["by_rank"][0][:6] == [2, 1.7, 0.3, 0.9, 0.5, 0.3]
    assert windows["p12_mid_W4"]["target_skew"]["slowest_rank"] == 7
    if fail:
        assert windows["p12_baseline_W3"]["failed"] == {"6": ["ValueError"]}
    sample = progress["captures"]["p12_mid_W4"]["ranks"]
    assert p12_run.check_rows(sample[:-1], "eager") == ["ranks"]
    sample[0]["stages"][2]["route"] = "1536xPW"
    assert "tp_disagreement" in p12_run.check_rows(sample, "eager")


@pytest.mark.parametrize("failure", ["", "start", "stop", "unmatched", "bounded", "model"])
def test_worker_limits_and_restores_even_on_error(tmp_path, monkeypatch, failure):
    actions = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, stop):
            return 3

    class Profiler:
        def start(self):
            actions.append("start")
            if failure == "start":
                raise ValueError("start")

        def stop(self):
            actions.append("stop")
            if failure == "stop":
                raise RuntimeError("stop")

    def make(path, mode, *, rank):
        assert path == tmp_path / "traces/p12_wide_W4_r5_ops" and rank == 5 and mode == "ops"
        return Profiler()

    def execute(step):
        actions.append(step.op.value)
        if failure == "model":
            raise RuntimeError("model")
        return 11

    monkeypatch.setattr(p12_worker, "make_profiler", make)
    monkeypatch.setenv("W_RUN", str(tmp_path))
    monkeypatch.setitem(
        sys.modules, "torch", NS(npu=NS(Event=Event, synchronize=lambda: actions.append("sync")))
    )
    w = p12_worker.WindowTraceWorker()
    w.rank = 5
    w.model_runner = runner = NS(_execute_loop_group=execute)
    assert w.w_p12_arm("p12_wide_W4", (0, [2048], 0)) == 5
    span = NS(request_id="private-prompt", token_start=0, token_count=2048, prefill=True)
    step = NS(
        op=NS(value="prelude"),
        spans=[span],
        cudagraph_mode_override=NS(name="PIECEWISE"),
        num_tokens_after_padding=2048,
    )
    try:
        if failure == "model":
            span.token_start = 2048
            with pytest.raises(RuntimeError, match="model"):
                runner._execute_loop_group(step)
        else:
            assert runner._execute_loop_group(step) == 11 and actions == ["prelude"]
            if failure != "unmatched":
                span.token_start = 2048
            if failure == "bounded":
                for _ in range(p12_worker.MAX_GROUPS + 3):
                    runner._execute_loop_group(step)
            else:
                for stage in measure.STAGES:
                    step.op.value = stage.rstrip("01")
                    span.depth = 1 if stage == "core1" else 0
                    assert runner._execute_loop_group(step) == 11
                runner._execute_loop_group(step)
    finally:
        record = w.w_p12_finish()
    assert runner._execute_loop_group is execute
    assert record["rank"] == 5 and "private-prompt" not in json.dumps(record)
    assert actions.count("start") == actions.count("stop") == int(failure != "unmatched")
    if failure:
        assert record["gaps"]
    else:
        assert not record["gaps"] and len(record["stages"]) == 4
        assert actions.count("sync") == 2 and actions[-1] == "coda"
        assert all(r["route"] == "2048xPW" and r["stream_ms"] == 3 for r in record["stages"])


def test_export_requires_correct_rank_metadata(tmp_path, monkeypatch, capsys):
    from experiments.glm54_w import profile_report
    from tests.test_glm54_profile import fixture

    folder = tmp_path / "p12_mid_graph_W4_r7_ops"
    export = fixture(folder)
    path = export.parent / "profiler_info_0.json"
    meta = json.loads(path.read_bytes())
    assert profile_report.check_trace(folder, rank=7)["gaps"] == ["rank"]
    meta["rank_id"] = 7
    path.write_text(json.dumps(meta))
    monkeypatch.setitem(
        sys.modules, "torch_npu.profiler.profiler", NS(analyse=lambda *args, **kw: None)
    )
    profile_report.export(folder)
    assert json.loads(capsys.readouterr().out.split("EXPORT_JSON=")[1])["status"] == "EXPORTED"
