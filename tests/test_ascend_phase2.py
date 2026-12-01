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


@torch.inference_mode()
def test_w4_off_fia_switch_on_cold_continuations(tiny):
    prompts = [[2 + i] * 272 for i in range(2)]
    for enabled in (False, True):
        engine = runner.engine(tiny, "B", 144, 2, 512, paged_prefill=enabled)
        try:
            row = runner.cohort(engine, prompts, 1, "target", audit=True)
            assert row["hits"] == [0, 0]
            assert row["spans"] == {f"target-{i}": [[0, 256], [256, 16]] for i in range(2)}
            assert row["drain"]["free_blocks"] == 144
            assert (row["fia"] > 0) == enabled
        finally:
            engine.close()


def test_w4_off_attribution_requires_candidate_control_and_matching_inputs():
    from copy import deepcopy

    from benchmarks.ascend_phase2 import w4_off

    spans = {f"target-{i}": [[s, 256] for s in range(0, 4096, 256)] for i in range(32)}
    cfg = dict(
        pool=5280,
        resident_limit=32,
        budget=1024,
        block=16,
        chunk=256,
        precision="bf16",
        hf32=False,
        execution={},
    )
    audit = dict(
        status="PASS",
        job=dict(case="W4", arm="A"),
        identity=dict.fromkeys(w4_off.IDENTITY),
        data=dict(
            config=cfg,
            hits=[0] * 32,
            input_sha="same",
            rows=131072,
            chunks=512,
            prefill_batches=151,
            spans=spans,
            primer_s=0,
            fia=0,
            sdpa=1,
            drain=dict(cache_entries=0, issues=[], free_blocks=5280),
            outputs=[dict(ids=[198] * 128, depths=[4] * 128, finish="length") for _ in range(32)],
        ),
    )
    audit["identity"]["sha"] = plan.BASE
    b0 = deepcopy(audit)
    b0["identity"]["sha"] = plan.FINAL
    b0["job"]["arm"] = "B"
    b0["data"]["config"]["execution"]["ascend_paged_prefill"] = False
    b1 = deepcopy(b0)
    b1["data"]["config"]["execution"]["ascend_paged_prefill"] = True
    b1["data"]["fia"] = 13152
    b1["data"]["outputs"][6]["ids"][8] = 447
    arms = dict(A=audit, B1=b1)
    assert w4_off.summarize(arms)["finding"] == "fia_observed_missing_same_revision_control"
    arms["B0"] = b0
    result = w4_off.summarize(arms)
    assert result["finding"] == "switch_reproduces_difference_on_candidate"
    assert result["pairs"]["B0/B1"]["differing_token_counts"] == {6: 1}
    b0["data"]["outputs"][6]["ids"][8] = 447
    assert w4_off.summarize(arms)["finding"] == "difference_persists_with_fia_disabled"
    b0["data"]["input_sha"] = "other"
    assert w4_off.summarize(arms)["finding"] == "invalid_controls"
