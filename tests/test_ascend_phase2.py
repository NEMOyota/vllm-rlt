"""Exercise acceptance code with real scheduling and the CPU FIA reference fixture."""

import json
from dataclasses import replace

import pytest
import torch

from benchmarks.ascend_phase2 import plan, report, scenarios
from benchmarks.ascend_phase2 import workload as runner
from tests.test_ascend_varlen_prefill import cpu_ouro_engine  # noqa: F401


def test_jobs_assign_pairs_and_retain_known_seeds():
    jobs = plan.jobs()
    assert len({j["name"] for j in jobs}) == len(jobs)
    for case in runner.WORKLOADS.keys() & {"W1", "W2", "W3", "W4", "W5"}:
        rows = [j for j in jobs if j["kind"] == "time" and j["case"] == case]
        assert len({j["slot"] for j in rows}) == 1
        assert "".join(j["arm"] for j in rows[:8]) == "ABCDDCBA"
        assert len(rows) == (16 if case == "W4" else 8)
    matrix = [j for j in jobs if j["kind"] == "matrix"]
    assert len(matrix) == 40 and all(len(j["cases"]) == 30 for j in matrix)
    assert {j["seed"] for j in matrix} == set(plan.SEEDS)
    assert runner.pool(runner.WORKLOADS["W4"]) == 5280


@pytest.fixture
def tiny(monkeypatch, cpu_ouro_engine):  # noqa: F811
    model, build = cpu_ouro_engine
    monkeypatch.setattr(runner, "StageEngine", build)
    return model


@torch.inference_mode()
def test_matrix_and_drain(tiny, monkeypatch):
    monkeypatch.setattr(
        scenarios, "FULL", {k: scenarios.FULL[k] for k in ("c4_h1", "evicted_p64", "repeat_p128")}
    )
    for arm in "BCD":
        rows = scenarios.numerical(tiny, 421559278, arm)
        assert all(v["hits"] == v["expected_hits"] for v in rows.values())
        assert all(len(o["ids"]) == 16 for v in rows.values() for o in v["outputs"])


@torch.inference_mode()
def test_cold_vs_primed_and_separate_audit(tiny, monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1),
        raising=False,
    )
    monkeypatch.setitem(
        runner.WORKLOADS,
        "W4",
        replace(
            runner.WORKLOADS["W4"],
            length=64,
            prefix=32,
            clients=8,
            hot_clients=8,
            outputs=4,
            residents=2,
        ),
    )
    monkeypatch.setitem(runner.BUDGET, "W4", 64)
    paired = []
    identity = dict.fromkeys(
        ("card", "local", "chip", "affinity", "cann", "torch", "torch_npu", "hf32")
    )
    for a in "BCD":
        x = runner.performance(tiny, "W4", a, False)
        y = runner.performance(tiny, "W4", a, True)
        assert x["outputs"] == y["outputs"] and x["hits"] == y["hits"]
        assert x["audit"] is None and y["audit"]["unreachable"] == 0
        assert x["latency"]["itl"] and len(x["raw"]["itl_ms"]) == 24
        if a == "C":
            assert x["hits"][0] == 0 and any(x["hits"])
        assert (x["inclusive_wall_s"] > x["wall_s"]) == (a == "D")
        for kind, name, data in (("time", f"W4-r1-{a}", x), ("audit", f"W4-audit-{a}", y)):
            paired.append(dict(kind=kind, case="W4", name=name, arm=a, round=1))
            if name != "W4-audit-C":
                (tmp_path / (name + ".json")).write_text(
                    json.dumps(dict(status="PASS", data=data, identity=identity))
                )
    (tmp_path / "manifest.json").write_text(json.dumps(dict(host="cpu", mode="npu", jobs=paired)))
    summary = report.generate(tmp_path)
    assert summary["scope_status"] == "INCOMPLETE"
    assert summary["performance_pairs"]
    assert all(p["status"] == "INCOMPLETE" for p in summary["performance_pairs"])
    assert not summary["formal_groups"]


@torch.inference_mode()
def test_persistent_sessions_and_pressure(tiny, monkeypatch):
    real = runner.engine

    def enable_finish(*args, **kwargs):
        e = real(*args, **kwargs)
        e._publish_generated_kv = True
        return e

    monkeypatch.setattr(scenarios, "engine", enable_finish)
    for name in ("S2", "S3"):
        result = scenarios.stability(tiny, name, 2)
        assert result["status"] == "PASS" and result["final"]["reclaimed_pool"] > 0


def test_missing_results_and_output_differences(tmp_path):
    m = dict(host="cpu", mode="npu", jobs=plan.jobs(["numeric"]))
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    assert report.generate(tmp_path)["scope_status"] == "INCOMPLETE"
    outputs = [dict(ids=[7, 8], depths=[4, 4], finish="length")]
    assert report.compare_outputs(outputs, [dict(outputs[0], ids=[7, 9])])["position"] == 2


def test_numerical_report_counts_independent_inputs(tmp_path):
    jobs = [dict(kind="matrix", name=f"seed-1-{arm}", seed=1, arm=arm) for arm in "ABCD"]
    (tmp_path / "manifest.json").write_text(json.dumps(dict(host="fixture", mode="npu", jobs=jobs)))
    for j in jobs:
        output = dict(ids=[7], depths=[4], finish="length")
        case = dict(fixture_sha="same", outputs=[output], hits=[0], expected_hits=[0])
        divergent = dict(case, outputs=[dict(output, ids=[9])] if j["arm"] == "D" else [output])
        data = dict(normal=case, counterexample=divergent)
        (tmp_path / (j["name"] + ".json")).write_text(json.dumps(dict(status="PASS", data=data)))
    result = report.generate(tmp_path)
    counts = result["status_counts"]
    assert counts["numerical_pairs"] == {"PASS": 6, "DIAGNOSTIC": 2}
    assert counts["numerical_inputs_compared"] == {"PASS": 1, "DIAGNOSTIC": 1}
    assert sum(counts["categories"].values()) == 7
    assert "B = candidate OFF, C = candidate cold cache" in (tmp_path / "REPORT.md").read_text()
