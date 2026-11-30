import json
from types import SimpleNamespace

import pytest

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


def test_w1_readback_audit_excludes_kv_writes_and_other_threads(tmp_path):
    from benchmarks import ascend_single_fia_ab as ab

    def span(name, t, d, tid=1, **extra):
        return dict(ph="X", pid=1, tid=tid, ts=str(t), dur=str(d), name=name, **extra)

    events = [
        span(ab.w1.ROI, 0, 100),
        span(ab.READ, 10, 10),
        span(ab.READ, 30, 10),
        span("aten::index_copy_", 5, 1),
        span("aten::index_copy_", 15, 1, tid=2),
        span("aten::index_copy_", 18, 1),
    ]
    for i, n in enumerate((128, 128, 32)):
        events.append(
            span("aten::index_select", 10 + i * 2, 1, args={"Input Dims": [[32, 16, 128], [], [n]]})
        )
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    counts = ab.readback_counts(path)
    assert counts["per_read_histogram"] == {"3,1": 1, "0,0": 1}
    assert counts["index_lengths"] == {"128": 2, "32": 1}


@pytest.mark.parametrize("flip", [False, True])
def test_paired_report_checks_token_after_prefill(tmp_path, monkeypatch, flip):
    from benchmarks import ascend_single_fia_ab as ab

    def run(model, work, seed, arm, state):
        changed = flip and (arm, state) == ("B", "HIT")
        return dict(
            state=state,
            arm=arm,
            issues=[],
            tokens=[[42, 11 if changed else 10]],
            target_sha256="target",
            donor_sha256=state,
            decode_sdpa_calls=96,
            ttft_p50_ms=100 if arm == "A" else 80,
        )

    monkeypatch.setattr(ab, "run_arm", run)
    monkeypatch.setattr(ab.gc, "collect", lambda: None)
    monkeypatch.setattr(ab.torch, "npu", SimpleNamespace(empty_cache=lambda: None), raising=False)
    args = SimpleNamespace(cases=["W1"], rounds=4, out=tmp_path, seed=1)
    assert ab.benchmark(args, None) == (not flip)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert [r["rounds"] for r in report["summary"]] == [4, 2, 2]
    assert report["summary"][0]["median_saved_ms"] == 20
    assert report["cache_output_status"] == ("DIFFERENCE" if flip else "PASS")
    assert report["summary"][0]["status"] == ("DIAGNOSTIC" if flip else "PASS")
