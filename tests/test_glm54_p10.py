"""P10 host transport, report semantics and isolation of optional failures."""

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
from tests.test_glm54_v9 import BudgetEngine


def test_resident_plan_and_source():
    assert ap.select("p10") == ["adaptive"]
    assert ap.sessions("adaptive") == {"resident": tuple(ap.P10_ARMS)}
    with pytest.raises(ValueError):
        ap.sessions("adaptive", isolated=True)
    opts = ap.engine_options("adaptive", "resident")
    assert opts["scheduler_cls"].endswith(".AdaptiveScheduler")
    assert opts["max_num_batched_tokens"] == 2048
    assert opts["gpu_memory_utilization"] == 0.96
    assert not {"num_gpu_blocks_override", "kv_cache_memory_bytes"} & opts.keys()
    assert opts["additional_config"]["rlt_ascend_piecewise_sizes"] == [128, 256, 512, 1024]
    for arm in ap.P10_ARMS:
        assert ap.engine_options("adaptive", arm) == opts
        assert ap.revision("adaptive", arm) == ap.P10_PIN
        assert ap.pw_scope("adaptive", arm) == "mixed_with_tails"
        assert ap.cases("adaptive", arm) == (*ap.PW_TRAFFIC, ap.REFILL, ap.W4)


class PolicyEngine(BudgetEngine):
    """Emit deterministic test counters. Real policy decisions run in prefill_cpu."""

    async def resume_generation(self):
        command = self.folder / "next_policy.json"
        if command.exists():
            assert json.loads(command.read_bytes()) == {"arm": self.arm}
            command.unlink()
            self.limit = dict(baseline=2048, adaptive1024=1024, adaptive512=512, occupancy=768)[
                self.arm
            ]
            self.widths = Counter()
        await super().resume_generation()

    def policy(self):
        if not self.arm:
            return
        spec = ap.P10_ARMS[self.arm]
        measure.write(
            self.folder / self.arm / "policy.json",
            dict(
                arm=self.arm,
                budget=2048,
                engine_limit=2048,
                window=8192,
                threshold=spec.threshold or 2048,
                adaptive=bool(spec.threshold),
                decode_aware=spec.decode_aware,
                page=128,
                chunk=2048,
                widths=dict(self.widths),
                caps={self.limit: sum(self.widths.values()) // 4},
                at_limit=self.widths[self.limit] // 4 if self.limit < 2048 else 0,
            ),
        )


def test_twenty_waves_and_rebuild(monkeypatch, tmp_path):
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
    root = tmp_path / "adaptive"
    folder = root / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = PolicyEngine("adaptive", folder)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 4096)}
    prompts[None] = [[i] * 128 for i in range(256)]
    job = dict(topic="adaptive", arm="resident", waves=1, sha=ap.P10_PIN)
    session = dict(**job, corpus={"rows": 256}, warnings=[], engine_loads=1, release="PASS", exit=0)
    asyncio.run(run.resident_suite(engine, folder, job, prompts, session, lambda _: None))
    assert not engine.paused and not session["warnings"]
    session["status"] = "COLLECTED"
    jobs = {"resident": session}
    ablate.save(root, jobs)
    raw = (root / "feedback.json").read_bytes()
    out = json.loads(raw)
    assert len(raw) < host.FEEDBACK_LIMIT and out["status"] == "COLLECTED"
    assert out["labels"] == dict(zip("ABCD", ap.P10_ARMS))
    assert len(list(folder.glob("*/*-wave1.json"))) == 20
    assert not list(folder.glob("*/*-wave2.json"))
    assert out["session"]["engine_loads"] == 1
    assert out["pw_sizes"] == [128, 256, 512, 1024]
    assert out["gap_order"] == ["p50", "p95", "p99", "max"]
    assert len(out["pairs"]) >= 3
    for arm, lim in zip(ap.P10_ARMS, (2048, 1024, 512, 768)):
        row = out["arms"][arm]["cases"][ap.W4]
        assert row["scheduler"]["caps"] == [lim, lim]
        assert row["scheduler"]["budget"] == 2048
        assert row["scheduler"]["max_admitted"] == lim
        assert row["scheduler"]["prefill_steps"] == 64 * ((4096 + lim - 1) // lim)
        assert row["prefill_replay_pct"] == (0 if arm == "baseline" else 100)
        assert row["gaps"][0] == 64 * 127
        assert len(row["itl_ms"]) == 4 and row["gaps"][1] == 0
    for pair in out["pairs"]:
        assert pair["cases"][ap.W4]["status"] == "MATCHED"
        assert not pair["cases"][ap.W4]["same_outputs"]
        assert pair["cases"][ap.W2]["status"] == "DIAGNOSTIC"
    assert ablate.rebuild(tmp_path, ["adaptive"], tmp_path / "offline") == 0
    assert json.loads((tmp_path / "offline/adaptive/feedback.json").read_bytes()) == out
    # A stale policy and coalesced events affect only their respective comparisons.
    cases = session["results"]["adaptive512"]["cases"]
    cases[ap.W2]["scheduler"][1]["adaptive"] = False
    events = cases[ap.REFILL]["waves"][0]["intervals"]
    events["coalesced"] = 1
    events["event_gap_ms"] = events.pop("itl_ms")
    result = report.summarize("adaptive", jobs)
    assert result["status"] == "REVIEW"
    rows = result["arms"]["adaptive512"]["cases"]
    assert "budget_unverified" in rows[ap.W2]["issues"]
    assert "itl_ms" not in rows[ap.REFILL] and rows[ap.REFILL]["event_gap_ms"]
    assert result["pairs"][1]["cases"][ap.W4]["status"] == "MATCHED"
    # A large cohort breakdown must never crowd the primary results out.
    rows[ap.W4]["cohorts"] = {"0-7": [42] * host.FEEDBACK_LIMIT}
    compact = json.loads(ablate.feedback_text(result))
    last = compact["arms"]["adaptive512"]["cases"][ap.W4]
    assert last["itl_ms"] and last["prefill_replay_pct"] == 100
