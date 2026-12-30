"""Exercise P11's resident client and reporting without importing device libraries."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan, v3_memory
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as report
from experiments.glm54_w import ablation_run as run
from tests.test_glm54_v2 import FakeEngine
from tests.test_glm54_v9 import BudgetEngine


class WindowEngine(BudgetEngine):
    async def resume_generation(self):
        path = self.folder / "next_policy.json"
        if path.is_file():
            assert json.loads(path.read_bytes()) == {"arm": self.arm}
            path.unlink()
            self.limit = ap.WINDOW_ARMS[self.topic][self.arm].scheduled_tokens
            self.widths = Counter()
        await FakeEngine.resume_generation(self)

    def policy(self):
        if self.arm:
            measure.write(
                self.folder / self.arm / "policy.json",
                dict(
                    arm=self.arm,
                    engine_limit=2048,
                    budget=self.limit,
                    chunk=self.limit,
                    window=8192,
                    widths=dict(self.widths),
                ),
            )


def test_plan():
    assert ap.select("p11") == ["p11"]
    assert ap.sessions("p11") == {"resident": tuple(ap.P11_ARMS)}
    with pytest.raises(ValueError):
        ap.sessions("p11", isolated=True)
    config = ap.engine_options("p11", "resident")
    assert config["gpu_memory_utilization"] == 0.96
    assert {"kv_cache_memory_bytes", "num_gpu_blocks_override"}.isdisjoint(config)
    assert config["additional_config"]["rlt_ascend_piecewise_sizes"] == [
        128,
        256,
        512,
        896,
        1024,
        1536,
    ]
    assert len(ap.piecewise_inventory("p11")) == 24
    for arm in ap.P11_ARMS:
        assert ap.engine_options("p11", arm) == config
        assert ap.revision("p11", arm) == ap.P11_PIN
        assert ap.cases("p11", arm) == (*ap.PW_TRAFFIC, ap.REFILL, ap.W4)


def test_p11_25_cases(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args, **kwargs):
        return dict(
            sizes=plan.SIZES,
            utilization=0.96,
            kv_blocks=1039,
            kv_tokens=65503,
            async_scheduling=True,
        ), [59600] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    root = tmp_path / "p11"
    folder = root / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = WindowEngine("p11", folder)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 4096)}
    prompts[None] = [[i] * 813 for i in range(256)]
    job = dict(topic="p11", arm="resident", waves=1, sha=ap.P11_PIN)
    session = dict(**job, corpus={"rows": 256}, warnings=[], engine_loads=1, release="PASS", exit=0)
    asyncio.run(run.resident_suite(engine, folder, job, prompts, session, lambda _: None))
    assert not engine.paused and not session["warnings"]
    session["status"] = "COLLECTED"
    jobs = {"resident": session}
    ablate.save(root, jobs)
    raw = (root / "feedback.json").read_bytes()
    out = json.loads(raw)
    assert len(raw) < host.FEEDBACK_LIMIT and out["status"] == "COLLECTED", out.get("error")
    assert out["labels"] == dict(zip("ABCDE", ap.P11_ARMS))
    assert len(list(folder.glob("*/*-wave1.json"))) == 25
    assert not list(folder.glob("*/*-wave2.json"))
    assert out["session"]["engine_loads"] == 1
    assert len(out["pairs"]) == 5
    assert out["pairs"][-1]["a"] == "mid" and out["pairs"][-1]["b"] == "mid_graph"
    assert out["pairs"][-1]["cases"][ap.W4]["status"] == "MATCHED"
    assert out["pairs"][0]["cases"][ap.W2]["notes"] == ["no_replay_896"]
    assert out["pairs"][0]["cases"][ap.pure_plan.SHARE[0].key]["status"] == "MATCHED"
    # At budget 1536 a 4096-token input leaves a graph-eligible 1024-token tail.
    for name, limit, coverage in zip(
        ap.P11_ARMS, (2048, 2048, 1536, 1536, 1024), (0, 0, 25, 100, 100)
    ):
        row = out["arms"][name]["cases"][ap.W4]
        assert row["scheduler"]["budget"] == row["scheduler"]["max_tokens"] == limit
        assert row["scheduler"]["window"] == 8192
        assert len(row["itl_ms"]) == 4 and row["gaps"][0] == 64 * 127
        assert row["prefill_replay_pct"] == coverage
    assert ablate.rebuild(tmp_path, ["p11"], tmp_path / "offline") == 0
    assert json.loads((tmp_path / "offline/p11/feedback.json").read_bytes()) == out

    # Retain physical coverage when a preempted request was recomputed.
    arm = session["results"]["baseline"]
    x = arm["cases"][ap.W4]
    x["waves"][0]["preemptions"] = 1
    x["counts"]["shape/prelude/continuation/0/2048/0/-"] = 1
    session["results"]["mid"]["cases"][ap.W2]["scheduler"][0]["window"] = 6144
    altered = report.summarize("p11", jobs)
    assert altered["status"] == "REVIEW"
    row = altered["arms"]["baseline"]["cases"][ap.W4]
    assert row["input_accounting"]["observed"] == [64, 64 * 4096 + 2048]
    assert "input_mismatch" in row["issues"] and row["prefill_replay_pct"] == 0
    assert "budget_unverified" in altered["arms"]["mid"]["cases"][ap.W2]["issues"]
    assert altered["pairs"][-1]["cases"][ap.W4]["status"] == "MATCHED"
    assert len(json.loads(ablate.feedback_text(altered))["arms"]) == 5


def test_p11_headroom(tmp_path):
    assert v3_memory.capture_headroom(tmp_path)["status"] == "INCOMPLETE"
    for i in range(8):
        (tmp_path / f"memory-rank{i}.jsonl").write_text(
            json.dumps(dict(phase="captured", free=(1700 - i) * v3_memory.MIB, retries=int(i == 6)))
        )
    value = v3_memory.capture_headroom(tmp_path)
    assert value["captured_min_mib"] == 1693 and value["retry_ranks"] == [6]
    assert value["status"] == "PRESSURE"
