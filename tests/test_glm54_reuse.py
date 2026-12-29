"""PR2 resident driver on a CPU stand-in for the eight-rank engine."""

import asyncio
import json
import sys
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan, v3_memory
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as report
from experiments.glm54_w import ablation_run as run
from tests.test_glm54_v2 import FakeEngine


def test_resident_only_and_source_selection(tmp_path, monkeypatch):
    assert ap.sessions("reuse") == {"resident": ("control", "inputs", "anchors", "linked")}
    assert set(ap.describe("reuse")["pins"].values()) == {ap.PINS["reuse"]}
    with pytest.raises(ValueError):
        ap.sessions("reuse", isolated=True)
    opts = ap.engine_options("reuse", "resident")
    assert opts["worker_extension_cls"].endswith(".ReuseWorker")
    assert opts["scheduler_cls"] == plan.options("rlt_tp8")["scheduler_cls"]
    assert opts["additional_config"] == dict.fromkeys(
        ("rlt_ascend_reuse_inputs", "rlt_ascend_reuse_anchors", "rlt_ascend_link_stages"), True
    )
    path = tmp_path / "missing.json"
    tok = NS(encode=lambda s, **kw: list(s.encode()))
    a, meta = run.prepare_prompts(tok, path, "reuse")
    assert meta["source"] == "synthetic_fixed"
    assert all(len(row) == 4096 for row in a[4096])
    assert len(a[128]) == 64 and len(a[4096]) == 8
    assert run.prepare_prompts(tok, path, "reuse") == (a, meta)
    path.write_text("changed")

    def check(src, digest):
        assert src == path and digest == plan.DIGEST
        raise ValueError("wrong digest")

    monkeypatch.setattr(measure, "read_sharegpt", check)
    with pytest.raises(ValueError, match="wrong digest"):
        run.prepare_prompts(tok, path, "reuse")


class ReuseEngine(FakeEngine):
    async def collective_rpc(self, method, args):
        rows = await super().collective_rpc(method, args)
        if method == "w_begin_arm":
            linked = self.arm == "linked"
            for row in rows:
                row.update(
                    allowed=dict(
                        inputs=self.arm != "control",
                        anchors=self.arm in ("anchors", "linked"),
                        linked=linked,
                        sizes=plan.SIZES,
                        graphs=24,
                        groups=7,
                        edges=[["core", 0, 4]] if linked else [],
                    ),
                    probe=dict(groups=7, packed=0, reordered=0),
                )
            self.counts["linked"] = int(linked)
        return rows

    def decode(self):
        super().decode()
        self.counts["prepared_promotions"] += int(self.arm != "control")
        self.counts["prepared_hits"] += 3
        self.counts["prepared_builds"] += 1
        self.counts["anchor_restored"] += int(self.arm in ("anchors", "linked"))
        self.counts["anchor_fallback"] += int(self.arm in ("control", "inputs"))
        self.counts["consumer_replays"] += 3
        self.counts["input_copies"] += 0 if self.arm == "linked" else 3


@pytest.mark.parametrize("waves", [1, 3])
def test_resident_driver_and_drift_report(monkeypatch, tmp_path, waves):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args, utilization=0.96):
        return dict(
            sizes=plan.SIZES,
            topology=[8, 8, 1],
            async_scheduling=True,
            mode="FULL_DECODE_ONLY",
            utilization=utilization,
            kv_blocks=1039,
            kv_tokens=65503,
        ), [59000] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 4096)}
    dest = tmp_path / "reuse"
    folder = dest / "resident/run/rlt_tp8"
    folder.mkdir(parents=True)
    engine = ReuseEngine("reuse", folder)
    spec = dict(topic="reuse", arm="resident", waves=waves, sha=ap.PINS["reuse"])
    info = dict(
        **spec,
        corpus=dict(rows=256, source="synthetic_fixed"),
        warnings=[],
        engine_loads=1,
        release="PASS",
        exit=0,
        sampled_peak_mib=[64000] * 8,
    )
    asyncio.run(run.resident_suite(engine, folder, spec, prompts, info, lambda phase: None))
    jobs = dict(resident=info)
    ablate.save(dest, jobs)
    raw = (dest / "feedback.json").read_bytes()
    assert len(raw) < host.FEEDBACK_LIMIT
    result = json.loads(raw)
    assert result["status"] == "COLLECTED"
    assert result["session"]["engine_loads"] == 1
    assert len(result["pairs"]) == 4
    for pair in result["pairs"]:
        assert pair["repeat_cross"]["changed"] == 3
        for case in pair["cases"].values():
            assert case["same_first"] and not case["same_outputs"]
            assert case["status"] == "MATCHED", case
    assert result["arms"]["linked"]["cases"][ap.W2]["direct_fraction"] == 1
    assert result["arms"]["anchors"]["cases"][ap.W2]["direct_fraction"] == 0
    assert result["arms"]["control"]["repeat"]["changed"] == 0
    assert result["arms"]["anchors"]["switch"]["anchor_probe_pass_ranks"] == 8
    assert ablate.rebuild(tmp_path, ["reuse"], tmp_path / "offline") == 0
    assert (tmp_path / "offline/reuse/feedback.json").read_bytes() == raw
    # No incremental hit on B or D, and one failed poison probe on C.
    rows = info["results"]
    rows["inputs"]["cases"][ap.W1]["waves"][-1]["dispatch"]["prepared_promotions"] = 0
    rows["linked"]["cases"][ap.W2]["waves"][0]["dispatch"]["input_copies"] = 192
    rows["anchors"]["switch"]["probes"][4]["reordered"] = 1
    pairs = report.summarize("reuse", jobs)["pairs"]
    assert "no_promotion" in pairs[0]["cases"][ap.W1]["notes"]
    assert "no_promotion" not in pairs[1]["cases"][ap.W1]["notes"]
    assert "anchor_probe_unverified" in pairs[1]["cases"][ap.W2]["notes"]
    assert "no_direct_input" in pairs[2]["cases"][ap.W2]["notes"]
    rows["linked"]["cases"].pop(ap.W1)
    assert report.summarize("reuse", jobs)["status"] == "REVIEW"


def test_paired_hbm_requires_both_tables(tmp_path):
    job = dict(topic="reuse", exit=0, release="PASS", sampled_peak_mib=[64000] * 8)
    for i in range(8):
        rows = [
            dict(phase="before"),
            dict(phase="captured", decode=24, unlinked=24, prefill=0),
            dict(phase="replay"),
        ]
        path = tmp_path / f"memory-rank{i}.jsonl"
        path.write_text("".join(json.dumps(dict(r, free=1 << 30)) + "\n" for r in rows))
    assert v3_memory.summarize(tmp_path, job)["verified_ranks"] == 8
    path.write_text(path.read_text().replace('"unlinked": 24', '"unlinked": 20'))
    assert v3_memory.summarize(tmp_path, job)["verified_ranks"] == 7
    assert v3_memory.summarize(tmp_path, job)["status"] == "REVIEW"
