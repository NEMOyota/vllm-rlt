"""CPU-only evidence tests. All events are fixtures and contain no model inputs."""

import json
from xml.etree import ElementTree

import pytest

from experiments.glm54_w import profile_figures as fig
from experiments.glm54_w import profile_timeline as pt


def dump(path, data):
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("wrapped", [True, False])
def test_stream_events_across_buffers(tmp_path, wrapped):
    rows = [{"ph": "X", "name": 'unicode 中 ] { " ' * 10, "ts": i} for i in range(40)]
    p = tmp_path / "trace.json"
    dump(p, {"traceEvents": rows} if wrapped else rows)
    assert list(pt.events(p, chunk=33)) == rows
    p.write_text(p.read_text()[:-3])
    with pytest.raises(ValueError):
        list(pt.events(p, chunk=37))


def test_overlay_and_window_handling():
    spans = list(pt.merged([60, 90, 30, 50, 10, 42, 15, 22]))
    assert spans == [(10, 50), (60, 90)]
    actual = pt.track(spans, 20, 60)
    assert actual["union_ms"] == 0.05
    assert actual["longest_internal_gap_ms"] == [0.03, 0.01]
    assert pt.track(spans, 0, 55)["longest_internal_gap_ms"] is None
    assert pt.clip(7, 8, 10, 20) == (0, 5)
    assert pt.clip(70, 8, 10, 20) is None


def fixture(work):
    run = work / "run"
    data = dict(
        mode="pair", profile_rank=0, product="8" * 40, warnings=[], status="EXPORTED", jobs={}
    )
    for ai, arm in enumerate(fig.ARMS):
        base = run / arm
        base.mkdir(parents=True)
        diag = {str(i): dict(ttft_ms=2300, queue_ms=100, after_schedule_ms=2180) for i in range(32)}
        state = dict(
            warnings=[],
            inputs_sha256="1" * 64,
            runtime=dict(topology=[8, 8, 1]),
            status="FINISHED",
            captures={},
            refill_diagnostic=dict(by_index=diag),
        )
        job = data["jobs"][arm] = dict(run=state, exports={}, exit=0)
        for case, n in (("W1", 128), ("W3", 4096)):
            for mode in ("ops", "full"):
                label = case + "_" + mode
                full = mode == "full"
                raw = base / "traces" / label / "foo_ascend_pt"
                out = raw / "ASCEND_PROFILER_OUTPUT"
                out.mkdir(parents=True)
                dump(raw / "profiler_info_0.json", dict(rank_id=0, torch_npu_version="2.1"))
                sig = state["captures"][label] = dict(
                    input=n, output=128, finish="length", preemptions=0
                )
                origin = 1_799_998_123_000_000
                first = 200_000 + ai * 100_000
                end = 900_000 + ai * 100_000
                dump(
                    base / (label + ".json"),
                    dict(
                        requests=[
                            dict(
                                **sig,
                                submit_wall_ns=origin * 1000,
                                first_wall_ns=(origin + first) * 1000,
                                end_wall_ns=(origin + end) * 1000,
                            )
                        ]
                    ),
                )
                for boundary, count in (("before", 3), ("after", 130)):
                    dump(
                        base / f"{label}-{boundary}-ranks.json",
                        [dict(rank=i, replays=dict.fromkeys(pt.STAGES, count)) for i in range(8)],
                    )
                events = [
                    dict(
                        ph="X",
                        pid=1,
                        tid=2,
                        cat="cpu_op",
                        name="private-name",
                        args={"Input": "secret text"},
                        ts=str(origin + 30),
                        dur=120_000,
                    ),
                    dict(
                        ph="X",
                        pid=1,
                        tid=4,
                        name="Runtime@rtLaunchKernel",
                        ts=origin + first + 1000,
                        dur=6000,
                    ),
                    dict(ph="X", pid=2, tid=1, name="other", ts=origin + first + 2000, dur=5000),
                    dict(
                        ph="M", pid=2, tid=0, name="process_name", args=dict(name="Ascend Hardware")
                    ),
                    dict(ph="M", pid=2, tid=1, name="thread_name", args=dict(name="Stream 1")),
                ]
                trace = out / "trace_view.json"
                dump(trace, events)
                (out / "kernel_details.csv").write_text(
                    f"Start Time(us),Duration(us),Type\n{origin + 1000},10000,Matmul\n"
                    f"{origin + first + 5000},6000,hcom_allReduce_\n"
                    f"{origin + first + 50000},5000,Other\n{origin + first + 51000},1000,Matmul\n"
                )
                (out / "operator_details.csv").write_text(
                    "Name,Call Stack\naten::copy_,/secret/vllm_rlt/worker/npu_graph.py(380)\n"
                )
                job["exports"][label] = dict(
                    flags=dict(record_shapes=full, with_stack=full, profile_memory=full),
                    status="EXPORTED",
                    gaps=[],
                    kernels=4,
                    ops=1,
                    trace_bytes=trace.stat().st_size,
                    kernel_work_us_top5={"Matmul": 1099.3},
                )
    dump(run / "summary.json", data)
    return run


def test_per_arm_alignment_and_no_raw_export(tmp_path):
    root = tmp_path / "pair"
    run = fixture(root)
    dest = tmp_path / "plots"
    dest.mkdir()
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*")}
    pt.extract(root, dest)
    assert before == {p: p.stat().st_mtime_ns for p in run.rglob("*")}
    assert (dest / "timeline.json").stat().st_size < 30_000
    result = pt.read(dest / "timeline.json")
    for case in ("W1", "W3"):
        data = result["cases"][case]
        assert data["status"] == "EXTRACTED"
        assert data["width_ms"] == 1000 and data["zoom_ms"] == 120
        a, b = [data["arms"][arm] for arm in fig.ARMS]
        assert a["first_ms"] == 200 and b["first_ms"] == 300
        assert a["named_rt_calls"]["after_first"] == {"kernel_launch": 1}
        assert a["overview"]["kernels"]["union_ms"] == 21
        assert a["zoom"]["kernels"] == b["zoom"]["kernels"]
        assert a["zoom"]["kernels"]["longest_internal_gap_ms"] == [11, 39]
        assert b["ops_ranks_at_127"] == b["full_ranks_at_127"] == 8
        assert b["full_sources"]["npu_graph"] == 1
    assert {p.name for p in dest.glob("*.svg")} == {"W1.svg", "W3.svg", "kernels.svg", "refill.svg"}
    for file in dest.iterdir():
        assert all(
            key not in file.read_text()
            for key in ("private-name", "secret", "1799998123", "Stream 1", "submit_wall_ns")
        )
        if file.suffix == ".svg":
            ElementTree.parse(file)


def test_clock_mismatch_and_missing_files_do_not_fabricate_tracks(tmp_path):
    run = fixture(tmp_path / "input")
    data = pt.read(run / "summary.json")
    fn = run / "native_tp8/W1_ops.json"
    req = pt.read(fn)
    for k in ("submit_wall_ns", "first_wall_ns", "end_wall_ns"):
        req["requests"][0][k] += 10**13
    dump(fn, req)
    (run / "rlt_tp8/W1_ops-before-ranks.json").unlink()
    d = pt.pair(run, "W1", data["jobs"])
    assert d["status"] == "REVIEW"
    assert "kernel_clock_or_coverage" in d["arms"]["native_tp8"]["review"]
    assert "ops_rank_files" in d["arms"]["rlt_tp8"]["review"]
    assert not d["arms"]["native_tp8"]["overview"]
    assert pt.pair(run, "W3", data["jobs"])["status"] == "EXTRACTED"
    data["jobs"]["native_tp8"]["run"]["inputs_sha256"] = "different"
    with pytest.raises(ValueError):
        fig.check_pair(data)
