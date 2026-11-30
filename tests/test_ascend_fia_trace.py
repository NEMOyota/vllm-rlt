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


@pytest.mark.parametrize("scenario", ["match", "new", "legacy", "resolved", "late"])
def test_paired_report_checks_token_after_prefill(tmp_path, monkeypatch, scenario):
    from benchmarks import ascend_single_fia_ab as ab

    seen = {}

    def run(model, work, seed, arm, state):
        key = arm, state
        seen[key] = seen.get(key, 0) + 1
        changed = state == "HIT" and (
            scenario == "legacy"
            or (scenario == "resolved" and arm == "A")
            or (arm == "B" and (scenario == "new" or (scenario == "late" and seen[key] == 4)))
        )
        return dict(
            state=state,
            arm=arm,
            issues=[],
            tokens=[[42, 11 if changed else 10]],
            target_sha256="target",
            donor_sha256="miss" if state == "MISS" else "shared",
            decode_sdpa_calls=96,
            ttft_p50_ms=100 if arm == "A" else 80,
        )

    monkeypatch.setattr(ab, "run_arm", run)
    monkeypatch.setattr(ab.gc, "collect", lambda: None)
    monkeypatch.setattr(ab.torch, "npu", SimpleNamespace(empty_cache=lambda: None), raising=False)
    args = SimpleNamespace(cases=["W1"], rounds=4, out=tmp_path, seed=1)
    assert ab.benchmark(args, None) == (scenario == "match")
    report = json.loads((tmp_path / "summary.json").read_text())
    stats = {(r["reference"], r["candidate"], r["cohort"]): r for r in report["summary"]}
    assert len(stats) == 8 * 3
    hot = stats["A_HIT", "B_HIT", "ALL"]
    assert hot["median_saved_ms"] == 20 and hot["median_change_pct"] == -20
    assert hot["median_reference_ms"] == hot["max_reference_ms"] == 100
    assert hot["improved_rounds"] == hot["rounds"] == 4
    assert stats["A_OFF", "A_HIT", "ALL"]["rounds"] == 2
    assert report["cache_output_status"] == (
        "PASS" if scenario in {"match", "late"} else "DIFFERENCE"
    )
    assert report["ab_status"] == ("PASS" if scenario in {"match", "legacy"} else "DIAGNOSTIC")
    assert [r["total"] for r in report["agreement_totals"]] == [8, 8]
    expected = {
        "match": "HIT_MATCHES_OFF",
        "late": "HIT_MATCHES_OFF",
        "legacy": "SAME_LEGACY_DIFFERENCE",
        "new": "NEW_HIT_VS_OFF_DIFFERENCE",
        "resolved": "LEGACY_DIFFERENCE_RESOLVED",
    }
    assert report["diagnoses"][0]["cache_effect"] == expected[scenario]
    assert report["diagnoses"][-1]["legacy_cache_differences"] is None
    if scenario == "late":
        d = report["diagnoses"][-1]
        assert d["hit_first_diff"] == dict(position=2, a=10, b=11)
        assert stats["A_HIT", "B_HIT", "DIAGNOSTIC"]["rounds"] == 1
        assert stats["A_HIT", "B_HIT", "PASS"]["rounds"] == 3
    runs = json.loads((tmp_path / "runs.json").read_text())
    assert len(runs) == 16
    with pytest.raises(ValueError, match="incomplete"):
        ab.report(args, runs[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        ab.report(args, runs + [runs[-1]])


def test_w1_audit_scopes_and_overlapping_tracks(tmp_path):
    import csv

    from benchmarks import ascend_single_fia_ab as ab

    def span(name, start, dur, pid=1, tid=1, **extra):
        return dict(ph="X", name=name, ts=str(start), dur=dur, pid=pid, tid=tid, **extra)

    capture = tmp_path / "capture"
    captures = {}
    for arm in ("A", "B"):
        folder = capture / arm
        folder.mkdir(parents=True)
        captures[arm] = dict(
            prefill_fia=96 if arm == "B" else 0,
            prefill_sdpa=96 if arm == "A" else 0,
            matches_clean=True,
        )
        events = [
            span(ab.w1.ROI, 0, 9600),
            dict(ph="M", name="process_name", pid=2, args={"name": "Ascend Hardware"}),
            dict(ph="M", name="process_name", pid=3, args={"name": "CANN"}),
        ]
        for i in range(96):
            t = i * 100
            events += [
                span(ab.WRITE, t, 3),
                span("aten::index_put_", t + 1, 1),
                span(ab.READ, t + 5, 80),
                span("aclLaunch", t + 10, 3, pid=3),
                span("attention" if arm == "A" else "FusedInferAttentionScore", t + 40, 20, pid=2),
                span("overlapping", t + 45, 10, pid=2, tid=2),
            ]
            if arm == "A":
                for j, n in enumerate((128, 128, 32)):
                    events.append(
                        span(
                            "aten::index_select",
                            t + 8 + 2 * j,
                            1,
                            args={"Input Dims": [[], [], [n]]},
                        )
                    )
                events.append(span("aten::index_copy_", t + 15, 1))
            else:
                events += [
                    span(ab.PAGED, t + 7, 70),
                    span("aten::add", t + 8, 5),
                    span(ab.FUSED, t + 15, 60),
                    span("aten::add", t + 18, 2),
                    span("layer_mapping", t + 22, 3, pid=2),
                ]
                if i == 0:
                    events += [
                        dict(ph=ph, cat="async_npu", id=1, pid=pid, tid=1, ts=ts)
                        for ph, pid, ts in (("s", 1, 10), ("f", 2, 22))
                    ]
        (folder / "trace_view.json").write_text(json.dumps(events))
    (capture / "captures.json").write_text(json.dumps(captures))
    assert ab.audit(SimpleNamespace(out=tmp_path, capture=capture))
    a, b = json.loads((tmp_path / "audit.json").read_text()).values()
    assert (a["kv_gathers"], a["q_gathers"], a["output_scatters"]) == (192, 96, 96)
    assert b["kv_gathers"] == b["q_gathers"] == b["output_scatters"] == 0
    assert b["write_host_ops"] == {"aten::index_put_": 96}
    assert b["block_table_host_ops"]["aten::add"]["count"] == 96
    assert b["block_table_host_ops"]["aten::add"]["inclusive_ms"] == pytest.approx(0.48)
    assert b["block_table_device"] == dict(
        mapping_host_ops=96, host_ops_with_flow=1, linked_device_tasks=1, linked_device_ms=0.003
    )
    assert a["block_table_device"]["linked_device_ms"] is None
    window = b["window"]
    assert window["cann_api_inclusive_ms"] == pytest.approx(0.288)
    assert window["visible_task_union_ms"] == pytest.approx(96 * 23 / 1000)
    assert window["no_visible_task_ms"] == pytest.approx(9.6 - 96 * 23 / 1000)
    with (tmp_path / "op_deltas.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert int(next(r for r in rows if r["op"] == "aten::index_select")["delta_count"]) == -288
