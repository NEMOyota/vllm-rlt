"""CPU-only behavioral fixtures. No torch_npu, model or distributed runtime required."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import (
    measure,
    plan,
    profile_host,
    profile_report,
    profile_run,
    profile_worker,
)


def fixture(folder, *, stack=True):
    full = folder.name.endswith("full")
    meta = dict(
        rank_id=0,
        config=dict(
            common_config=dict(
                activities=["ProfilerActivity.CPU", "ProfilerActivity.NPU"],
                with_stack=full,
                record_shapes=full,
                profile_memory=full,
                with_modules=False,
                with_flops=False,
            ),
            experimental_config={"_profiler_level": "Level1"},
        ),
    )
    raw = folder / "r0_1_ascend_pt"
    export = raw / "ASCEND_PROFILER_OUTPUT"
    export.mkdir(parents=True)
    (raw / "profiler_info_0.json").write_text(json.dumps(meta))
    (export / "trace_view.json").write_text('[{"ph":"X","name":"aten::mm"}]')
    (export / "kernel_details.csv").write_text("Type,Duration(us)\nMatMul,0.4\nMatMul,0.3\n")
    frame = "private.py:122" if stack else ""
    data = f"aten::mm,256;256,{frame}\n" if full else "aten::mm,,\n"
    (export / "operator_details.csv").write_text("Name,Input Shapes,Call Stack\n" + data)
    if full:
        (export / "memory_record.csv").write_text("Timestamp(us),Total Allocated(MB)\n123,1.2\n")
    return export


@pytest.mark.parametrize("mode", ["ops", "full"])
def test_export_checks_data_without_copying_raw_frames(tmp_path, mode):
    folder = tmp_path / ("probe_" + mode)
    export = fixture(folder)
    report = profile_report.check_trace(folder)
    assert report["status"] == "EXPORTED" and report["kernels"] == 2
    assert report["kernel_work_us_top5"] == {"MatMul": 0.7}
    assert "private.py" not in json.dumps(report)
    (export / "trace_view.json").write_text("[]")
    (export / "kernel_details.csv").write_text("Type,Duration(us)\n")
    report = profile_report.check_trace(folder)
    assert report["status"] == "REVIEW" and "npu_kernels" in report["gaps"]


def test_export_flags_alone_are_inadequate(tmp_path):
    folder = tmp_path / "W3_full"
    export = fixture(folder, stack=False)
    (export / "memory_record.csv").write_text("Timestamp(us),Total Allocated(MB)\n")
    report = profile_report.check_trace(folder)
    assert report["status"] == "REVIEW" and report["gaps"] == ["stacks", "memory"]


def test_two_independent_worker_sessions(tmp_path, monkeypatch):
    import torch

    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        return NS(start=lambda: calls.append("start"), stop=lambda: calls.append("stop"))

    def handler(path, worker_name, analyse_flag):
        assert worker_name == "r0" and not analyse_flag
        assert Path(path).is_dir()
        return lambda: None

    npu = NS(
        profile=build,
        tensorboard_trace_handler=handler,
        ProfilerActivity=NS(CPU="cpu", NPU="npu"),
        ProfilerLevel=NS(Level1="Level1"),
        AiCMetrics=NS(PipeUtilization="pipe"),
        ExportType=NS(Text="text"),
        _ExperimentalConfig=NS,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", NS(profiler=npu))
    monkeypatch.setitem(sys.modules, "torch_npu.profiler", npu)
    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    monkeypatch.setenv("W_RUN", str(tmp_path))
    worker = profile_worker.ProfileWorker()
    for rank in (1, 0):
        worker.rank = rank
        for mode in profile_worker.MODES:
            worker.w_profile_begin("trial_" + mode, mode)
            if rank == 0:
                with pytest.raises(RuntimeError, match="already_active"):
                    worker.w_profile_begin("second", mode)
            worker.w_profile_end()
    assert len(calls) == 6 and calls[1:3] == calls[4:6] == ["start", "stop"]
    for k in ("with_stack", "record_shapes", "profile_memory"):
        assert (calls[0][k], calls[3][k]) == (False, True)
    assert calls[3]["with_modules"] is False


def test_missing_stats_not_queue_zero():
    assert profile_run.timings(None) == {}
    m = NS(queued_ts=20, scheduled_ts=21, first_token_ts=22.5, num_preemptions=0)
    t = profile_run.timings(m)
    assert t["queue_ms"] == 1000 and t["after_schedule_ms"] == 1500
    m.num_preemptions = 1
    assert profile_run.timings(m) == {}
    m.num_preemptions = 0
    m.first_token_ts = 12
    assert profile_run.timings(m) == {}
    rows = [dict(ttft_ms=i, **t) for i in range(16)]
    rows[-1].pop("queue_ms")
    group = profile_run.cohorts(rows)
    assert group["8-15"]["timed"] == 7 and group["8-15"]["queue_ms"] is None
    assert group["0-7"]["ttft_ms"] == [3.5, 6.65]


class Engine:
    def __init__(self):
        self.active = False
        self.calls = []
        self.sessions = []
        self.replays = 0

    async def collective_rpc(self, method, args=()):
        if method == "w_profile_begin":
            assert not self.active
            self.sessions.append(args)
            self.active = True
        else:
            assert method == "w_profile_end" and self.active
            self.active = False
        return list(range(8))

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        self.calls.append((len(prompt["prompt_token_ids"]), self.active, request_id))
        await asyncio.sleep(0)
        m = NS(queued_ts=12, scheduled_ts=13, first_token_ts=17, num_preemptions=0)
        self.replays += params.max_tokens - 1
        for finished in (False, True):
            choice = NS(
                token_ids=[18] * (params.max_tokens - 1 if finished else 1),
                finish_reason="length" if finished else None,
            )
            yield NS(outputs=[choice], finished=finished, metrics=m)


@pytest.mark.parametrize("arm", plan.ARMS)
def test_full_suite_same_inputs_short_captures_only(tmp_path, monkeypatch, arm):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )
    monkeypatch.setattr(profile_run, "RESERVE_GIB", 0)

    async def inventory(engine, arm, folder, label):
        row = plan.options(arm)
        for key in (
            "topology",
            "async_depth",
            "mode",
            "sizes",
            "kv_dtype",
            "kv_tokens",
            "kv_blocks",
            "utilization",
            "prefix",
            "chunked",
            "max_len",
            "max_seqs",
            "budget",
            "attention",
        ):
            row[key] = None
        if arm == "rlt_tp8":
            row["replays"] = dict.fromkeys(measure.STAGES, engine.replays)
        return row, []

    monkeypatch.setattr(measure, "inventory", inventory)
    info = {"warnings": [], "captures": {}}
    engine = Engine()
    prompts = {128: [[10] * 128] * 64, 4096: [[11] * 4096] * 64}
    asyncio.run(profile_run.run_suite(engine, tmp_path, arm, prompts, info, lambda label: None))
    assert len(engine.calls) == 8 * 2 + 4 + 2 * 32
    assert [width for width, active, _ in engine.calls if active] == [128, 128, 4096, 4096]
    assert [mode for _, mode in engine.sessions] == ["ops", "full"] * 2
    assert not info["warnings"] and len(info["captures"]) == 4
    assert info["groups_p50_p95_ms"]["24-31"]["after_schedule_ms"] == [4000, 4000]
    diag = info["refill_diagnostic"]
    assert len(diag["by_index"]) == 32 and len(diag["center_indices"]) == 2
    assert diag["by_index"]["23"]["queue_ms"] == 1000
    assert diag["by_index"]["25"]["after_schedule_ms"] == 4000
    expected = [127] * 4 if arm == "rlt_tp8" else None
    assert info["captures"]["W1_ops"]["replays"] == expected
    assert not engine.active


def test_generation_failure_closes_profile(tmp_path, monkeypatch):
    async def fail(*args):
        raise ValueError("lost_request")

    monkeypatch.setattr(profile_run, "recorded_wave", fail)
    engine = Engine()
    with pytest.raises(ValueError, match="lost_request"):
        asyncio.run(profile_run.capture(engine, None, [], tmp_path, "W1_ops", "ops"))
    assert not engine.active


def test_probe_export_defect_does_not_skip_other_mode(tmp_path, monkeypatch):
    run = tmp_path / "run"
    tmp_path.chmod(0o700)
    monkeypatch.setattr(profile_host, "WORK", tmp_path)
    monkeypatch.setattr(profile_host, "RUN", run)
    monkeypatch.setattr(profile_host, "RESERVE_GIB", 0)
    monkeypatch.setattr(profile_host, "MOUNT", (tmp_path, Path("/models")))
    monkeypatch.setenv("PROFILE_REFERENCE", "not-read")
    monkeypatch.setenv("RLT_SHAREGPT_PATH", "not-read")
    host = profile_host.host
    monkeypatch.setattr(host, "container", lambda a: ("cid", "time"))
    monkeypatch.setattr(host, "idle", lambda cid: ({"1"}, [3400] * 8))

    def supervise(cmd, folder):
        assert "experiments.glm54_w.profile_worker" in cmd and "bootstrap.py" not in str(cmd)
        return 0, []

    monkeypatch.setattr(host, "supervise", supervise)
    monkeypatch.setattr(host, "release", lambda *args: ("PASS", [3400] * 8))

    def export(cid, folder, label):
        if label == "probe_ops":
            raise OSError()
        return {"status": "EXPORTED"}

    monkeypatch.setattr(profile_host, "export_one", export)
    assert profile_host.execute("probe") == 2
    saved = json.loads((run / "feedback.txt").read_text())
    assert saved["status"] == "REVIEW"
    assert saved["jobs"]["probe"]["exports"]["probe_full"]["status"] == "EXPORTED"


def test_previous_waves_keep_cohorts_and_interpolation_separate():
    from experiments.glm54_w.profile_groups import split

    case = profile_run.REFILL
    waves = [
        dict(case=case.key, wave=wave, requests=[{"ttft_ms": offset + 32 - i} for i in range(32)])
        for wave, offset in enumerate((5000, 0, 100, 1))
    ]
    summary = split(waves, case)
    assert summary["all_ms"] == [17.5, 31.45]
    assert summary["first_ms"] == [25.5, 32.25]
    assert summary["refill_ms"] == [9.5, 16.25]
    assert summary["last8_ms"] == [5.5, 8.65]
    assert summary["center_index_ms"][0] == [[16, 16], [15, 17]]
    with pytest.raises(ValueError, match="wave_numbers"):
        split(waves[:-1], case)


def test_previous_missing_data_not_treated_as_success(tmp_path, monkeypatch):
    from experiments.glm54_w.profile_groups import history

    monkeypatch.setenv("RLT_NATIVE_WORK", str(tmp_path / "missing"))
    res = history(tmp_path)
    assert res["native_tp8"]["review"] == "FileNotFoundError"
    assert res["rlt_tp8"]["review"] == "FileNotFoundError"
