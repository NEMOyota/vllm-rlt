import json

from benchmarks.ascend_single_fia import PAGES, PROFILE_METHODS, reparse


def test_reparse_mixed_decimal_timestamps_without_npu(tmp_path):
    events = [dict(ph="M", name="process_name", pid=2, args={"name": "Ascend Hardware"})]
    for i, (page, method) in enumerate((p, m) for p in PAGES for m in PROFILE_METHODS):
        t = 10 * i
        events.extend(
            [
                dict(ph="X", pid=1, ts=str(t), dur=9.0, name=f"p003/w1/{page}/scattered/{method}"),
                dict(ph="X", pid=2, ts=t + 1, dur="4.25", name="FusedInferAttentionScore"),
                dict(ph="X", pid=3, ts=str(t + 1), dur="1.5", name="Node@launch", cat="runtime"),
            ]
        )
    trace = tmp_path / "w1-trace.json"
    trace.write_text(json.dumps(events))
    out = tmp_path / "parsed"
    out.mkdir()
    assert reparse(tmp_path, out, ["w1"]) == 0
    assert (out / "profile_windows.csv").read_text().count("4.25") >= 4
    assert json.loads((out / "summary.json").read_text())["matches_unprofiled"] is None
    assert json.loads(trace.read_text()) == events
