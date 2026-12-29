"""Dry-run all profiler windows without an accelerator or customer inputs."""

import asyncio
import json
import sys
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import host, measure, profile_host, v71_report, v71_run, v71_worker
from tests.test_glm54_v5 import CapacityEngine


def test_v71_fixed_shapes_can_use_offline_fallback(tmp_path):
    assert ap.select("v71") == ["pw_profile"]
    assert ap.sessions("pw_profile") == {"resident": ("control", "wide")}
    assert ap.PINS["pw_profile"] == ap.PINS["piecewise"]
    tokenizer = NS(encode=lambda text, **kw: list(range(len(text))))
    prompts, info = run.prepare_prompts(tokenizer, tmp_path / "absent", "pw_profile")
    assert info["source"] == "synthetic_fixed"
    for case, lengths in ap.PROFILE_PROBES.items():
        batch = ap.batch(case, prompts)
        assert tuple(map(len, batch)) == lengths
        assert sum(lengths) == case.width
    with pytest.raises(FileNotFoundError):
        run.prepare_prompts(tokenizer, tmp_path / "absent", "pw_mix")


class TraceEngine(CapacityEngine):
    label = None

    async def collective_rpc(self, method, args):
        if method == "w_trace_open":
            assert self.label is None and not self.paused
            (self.label,) = args
            return list(range(8))
        if method == "w_trace_close":
            assert self.label and not self.paused
            path = self.folder / "traces" / self.label / "worker_ascend_pt/ASCEND_PROFILER_OUTPUT"
            path.mkdir(parents=True)
            (path / "kernel_details.csv").write_text(
                "Type,Start Time(us),Duration(us)\n"
                "MatMul,0,1000\nHcomAllReduce,500,900\nHccl,600,200\nAttention,1700,300\n"
            )
            self.label = None
            rows = [dict(rank=i) for i in range(8)]
            rows[0]["stages"] = [dict(stage=s, host_ms=2.4, stream_ms=5) for s in measure.STAGES]
            return rows
        return await super().collective_rpc(method, args)

    def decode(self):
        pytest.fail("profile window must stop before decode")

    async def add_request(self, request_id, prompt, params, data_parallel_rank):
        assert self.label and params.max_tokens == 1
        return await super().add_request(request_id, prompt, params, data_parallel_rank)


@pytest.mark.parametrize("fail", [True, False])
def test_v71_profile_and_partial_exports(tmp_path, monkeypatch, fail):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )
    monkeypatch.setattr(v71_run, "RESERVE_GIB", 0)
    monkeypatch.setattr(v71_report, "RESERVE_GIB", 0)
    root = tmp_path / "pw_profile/resident"
    folder = root / "run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = TraceEngine("pw_profile", folder)
    prompts = {n: [[j] * n for j in range(16)] for n in (128, 1024, 4096)}
    job = dict(topic=engine.topic, sha=ap.PINS[engine.topic], corpus={"source": "synthetic_fixed"})
    job["results"] = {
        a: dict(cases={c.key: dict(median=dict(ttft50=123)) for c in ap.PROFILE_PROBES})
        for a in ("control", "wide")
    }
    asyncio.run(v71_run.profile_suite(engine, folder, job, prompts))
    assert not engine.paused and engine.label is None
    assert engine.released == [16, 16, 8, 1] * 2
    windows = host.progress(folder / "profile")["captures"]
    assert len(windows) == 8 and all(
        w["route_verified"] and not w["gaps"] for w in windows.values()
    )

    def export_one(cid, root, label):
        if fail and label == "control_Profile16x128_ops":
            raise ValueError("malformed trace")
        return {"status": "EXPORTED", "trace_bytes": 100}

    monkeypatch.setattr(profile_host, "export_one", export_one)
    assert v71_report.export("mock", root, job) == ("REVIEW" if fail else "EXPORTED")
    data = (root.parent / "profile.json").read_bytes()
    assert len(data) < host.FEEDBACK_LIMIT
    traces = json.loads(data)["traces"]
    assert sum(r["status"] == "EXPORTED" for r in traces.values()) == 8 - int(fail)
    k = traces["wide_Profile1x2048_ops"]["kernels"]
    assert k["busy_ms"] == 1.7 and k["gap_ms"] == 0.3
    assert k["collective_union_ms"] == 0.9 and k["collective_overlap_ms"] == 0.5


def test_event_wrapper_restored_without_per_group_sync(monkeypatch):
    actions = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            actions.append("event")

        def elapsed_time(self, stop):
            assert actions[-1] == "end"
            return 3.5

    npu = NS(Event=Event, synchronize=lambda: actions.append("sync"))
    monkeypatch.setitem(sys.modules, "torch", NS(npu=npu))
    worker = v71_worker.TraceWorker()
    worker.rank = 0
    worker.w_profile_begin = lambda *args: actions.append("begin")
    worker.w_profile_end = lambda: actions.append("end")

    def execute(step):
        actions.append("execute")
        return 42

    runner = worker.model_runner = NS(_execute_loop_group=execute)
    assert worker.w_trace_open("shape_ops") == 0
    assert runner._execute_loop_group(NS(op=NS(value="core"), spans=[NS(depth=1)])) == 42
    row = worker.w_trace_close()["stages"][0]
    assert row["stage"] == "core1" and row["stream_ms"] == 3.5
    assert runner._execute_loop_group is execute
    assert actions == ["begin", "event", "execute", "event", "sync", "end"]
