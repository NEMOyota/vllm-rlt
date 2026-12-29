"""Resident scheduler-budget experiment. CPU tests require no model or accelerator."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as report
from experiments.glm54_w import ablation_run as run
from tests.test_glm54_v2 import FakeEngine
from tests.test_glm54_v5 import CapacityEngine


def test_same_engine_and_workloads():
    (topic,) = ap.select("v9")
    assert ap.sessions(topic) == {"resident": ("baseline", "wide", "chunked")}
    with pytest.raises(ValueError):
        ap.sessions(topic, isolated=True)
    assert ap.PINS[topic] == ap.PINS["pw_mix"]
    common = ap.engine_options(topic, "resident")
    assert common["max_num_batched_tokens"] == 2048 and common["enable_chunked_prefill"]
    assert common["scheduler_cls"].endswith(".BudgetScheduler")
    assert len(ap.piecewise_inventory(topic)) == 20
    for arm, budget, width in (
        ("baseline", 2048, 1024),
        ("wide", 2048, 2048),
        ("chunked", 1024, 1024),
    ):
        assert ap.engine_options(topic, arm) == common
        assert ap.pw_scope(topic, arm) == "mixed_with_tails"
        assert ap.pw_sizes(topic, arm) == tuple(s for s in ap.PIECEWISE_SIZES if s <= width)
        assert ap.BUDGET_ARMS[arm].scheduled_tokens == budget
        assert ap.cases(topic, arm) == (*ap.PW_TRAFFIC, ap.REFILL, ap.W4)


class BudgetEngine(CapacityEngine):
    """Only emulate the async transport and counters. Real scheduler tests live in prefill_cpu."""

    async def resume_generation(self):
        command = self.folder / "next_policy.json"
        if command.exists():
            assert json.loads(command.read_bytes()) == {"arm": self.arm}
            command.unlink()
            self.limit = ap.BUDGET_ARMS[self.arm].scheduled_tokens
            self.widths = Counter()
        await super().resume_generation()

    def policy(self):
        if self.arm:
            measure.write(
                self.folder / self.arm / "policy.json",
                dict(
                    arm=self.arm,
                    budget=self.limit,
                    chunk=self.limit,
                    engine_limit=2048,
                    window=4 * self.limit,
                    widths=dict(self.widths),
                ),
            )

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        n = len(prompt["prompt_token_ids"])
        self.split_prompt(n, 0, self.limit)
        for start in range(0, n, self.limit):
            self.widths[min(self.limit, n - start)] += 4
        async for event in FakeEngine.generate(
            self, prompt, params, request_id, data_parallel_rank
        ):
            yield event


def test_v9_one_wave_triplet_and_diagnostic_isolation(monkeypatch, tmp_path):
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
    root = tmp_path / "pw_budget"
    folder = root / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = BudgetEngine("pw_budget", folder)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 4096)}
    prompts[None] = [[i] * 128 for i in range(256)]
    job = dict(topic="pw_budget", arm="resident", waves=1, sha=ap.V8_PIN)
    session = dict(**job, corpus={"rows": 256}, warnings=[], engine_loads=1, release="PASS", exit=0)
    asyncio.run(run.resident_suite(engine, folder, job, prompts, session, lambda _: None))
    assert not engine.paused and not session["warnings"]
    session["status"] = "COLLECTED"
    jobs = {"resident": session}
    ablate.save(root, jobs)
    data = (root / "feedback.json").read_bytes()
    assert len(data) < host.FEEDBACK_LIMIT
    out = json.loads(data)
    assert out["status"] == "COLLECTED"
    assert out["labels"] == dict(A="baseline", B="wide", C="chunked")
    assert len(list(folder.glob("*/*-wave1.json"))) == 15
    assert not list(folder.glob("*/*-wave2.json"))
    ab, ac, bc = out["pairs"]
    assert [(p["a"], p["b"]) for p in out["pairs"]] == [
        ("baseline", "wide"),
        ("baseline", "chunked"),
        ("wide", "chunked"),
    ]
    for pair in (ab, ac, bc):
        assert pair["cases"][ap.W4]["status"] == "MATCHED"
        assert not pair["cases"][ap.W4]["same_outputs"]
    assert ab["cases"][ap.W2]["notes"] == ["no_wide_replay"]
    assert ac["cases"][ap.W2]["notes"] == ["budget_not_binding_in_reference"]
    for arm, limit, hits in (("baseline", 2048, 0), ("wide", 2048, 128), ("chunked", 1024, 256)):
        row = out["arms"][arm]["cases"][ap.W4]
        # Count the measured batch only, without the eight warmup prompts.
        assert row["scheduler"]["steps"] == 4 * 64 * (4096 // limit)
        assert row["scheduler"]["max_tokens"] == limit
        assert row["max_live"] == [limit] * 4
        assert row["stage_hits"] == [hits] * 4
        assert row["prefill_replay_pct"] == (100 if hits else 0)
        assert row["itl_ms"] and row["post_wave_min_mib"] == 893
    assert ablate.rebuild(tmp_path, ["pw_budget"], tmp_path / "offline") == 0
    assert json.loads((tmp_path / "offline/pw_budget/feedback.json").read_bytes()) == out
    # Missing optional telemetry or an observed overrun only downgrades the affected rows.
    cases = session["results"]["chunked"]["cases"]
    cases[ap.W2].pop("scheduler")
    cases[ap.REFILL]["scheduler"][1]["widths"]["1025"] = 1
    reduced = report.summarize("pw_budget", jobs)
    assert reduced["status"] == "REVIEW"
    rows = reduced["pairs"][1]["cases"]
    assert "budget_unverified" in rows[ap.W2]["notes"]
    assert "schedule_width_mismatch" in rows[ap.REFILL]["notes"]
    assert rows[ap.W4]["status"] == "MATCHED"


def test_large_scheduler_report_retains_latency_and_fallbacks():
    point = dict(
        cohorts={"0-7": [0] * host.FEEDBACK_LIMIT},
        itl_ms=[1, 2, 3],
        miss={"row_split": 4},
        scheduler={"max_tokens": 1024},
    )
    data = dict(topic="pw_budget", arms={"chunked": {"cases": {ap.W4: point}}}, pairs=[])
    compact = json.loads(ablate.feedback_text(data))["arms"]["chunked"]["cases"][ap.W4]
    assert compact == dict(itl_ms=[1, 2, 3], miss={"row_split": 4}, scheduler={"max_tokens": 1024})
