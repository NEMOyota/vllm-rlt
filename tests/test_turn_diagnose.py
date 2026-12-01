import json
from copy import deepcopy

import torch

from benchmarks import ascend_generated_kv as turn
from benchmarks.ascend_phase2 import turn_diagnose as runner
from benchmarks.ascend_phase2.turn_capture import control, unchanged
from benchmarks.ascend_phase2.turn_diagnose import LABELS, operator_ok
from tests.test_ascend_varlen_prefill import cpu_ouro_engine  # noqa: F401


@torch.inference_mode()
def test_two_turn_controls_and_conditional_replay(cpu_ouro_engine, monkeypatch, tmp_path):  # noqa: F811
    model, build = cpu_ouro_engine
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(311)
        model.apply(model._initialize)

    def cpu_engine(*args, **kwargs):
        engine = build(*args, **kwargs)
        engine._publish_generated_kv = kwargs["cache_config"].enable_prefix_caching
        return engine

    monkeypatch.setattr(turn, "StageEngine", cpu_engine)
    monkeypatch.setitem(turn.CASES, "tiny", turn.Dialogue(32, 32, 8, 6))
    monkeypatch.setattr(turn, "CHUNK", 32)
    monkeypatch.setattr(turn, "POOL", 80)
    runs = {}
    for label in LABELS:
        j = dict(
            case="tiny",
            policy=label[0],
            paged=label.endswith("1"),
            position=3,
            competitors=[17, 24],
            seed=771,
        )
        data = control(model, j, tmp_path / label)
        runs[label] = data
        row = data["row"]
        assert not row["issues"] and data["head"]["history"] == row["second"]["tokens"][0][:2]
        assert row["second"]["hits"] == [{"A": 0, "B": 32, "C": 48}[label[0]]]
        if label[0] == "C":
            states = json.loads((tmp_path / label / "lifecycle.json").read_text())
            assert unchanged(states) and list(states) == [
                "before_publish",
                "cache_only",
                "borrowed",
                "before_release",
            ]
            assert [s["depths"][0]["refs"][0] for s in states.values()] == [1, 1, 2, 2]
            bad = deepcopy(states)
            bad["borrowed"]["depths"][2]["v"][0] = "corrupt"
            assert not unchanged(bad)
        if label in ("B1", "C1"):
            assert operator_ok(data["operator"])
    for r in runs.values():
        assert turn.compare(runs["A1"]["row"], r["row"])["same_second_input"]
    scan = runs["B0"]["scan"]
    assert scan["interval"] == [32, 48]
    for pos in {scan["first_position"] or 32, 35}:
        j.update(policy="B", paged=False, trace_position=pos)
        detail = control(model, j, tmp_path / f"detail{pos}")["detail"]
        assert detail["token_ids"]["decode"] == detail["token_ids"]["prefill"]
        assert detail["position"] == pos and detail["stages"][0]["stage"] == "embedding"

    # Exercise the same on-disk report and evidence gates as the B3 launcher.
    monkeypatch.setitem(runner.CASES, "tiny", ("turn-tiny", 771, "5", 3, [17, 24, 17]))
    identity = dict.fromkeys((*runner.IDENTITY, "sha"), "cpu-test")
    ref = json.loads(
        json.dumps(dict(rows={a: runs[a + "1"]["row"] for a in "ABC"}, identity=identity))
    )
    for label, data in runs.items():
        job = runner.job("tiny", ref, label)
        (tmp_path / label).rename(tmp_path / job["name"])
        runner.save(
            tmp_path / (job["name"] + ".json"),
            dict(job=job, identity=identity, status="PASS", data=data),
        )
    summary = runner.assess(tmp_path, "tiny", ref, preliminary=True)
    assert summary["matched_real_off_on_sample"] == {"B": True, "C": True}
    assert summary["b0_decode_matches_c0_borrowed"]
    assert summary["sampled_fia_within_tolerance"] == {"B1": True, "C1": True}
    if summary["detail_needed"]:
        j = runner.job("tiny", ref, "B0", summary["trace_position"])
        data = control(model, j, tmp_path / j["name"])
        runner.save(
            tmp_path / (j["name"] + ".json"),
            dict(job=j, identity=identity, status="PASS", data=data),
        )
    assert runner.write_report(tmp_path, {"tiny": ref})
    assert "top-2 margin" in (tmp_path / "REPORT.md").read_text()

    # An A-only outlier cannot be attributed using a B-only operator replay.
    common = list(runs["B0"]["row"]["second"]["tokens"][0])
    for label in LABELS:
        filename = tmp_path / f"tiny-{label}.json"
        raw = runner.read(filename)
        ids = list(common)
        if label == "A1":
            ids[-1] = (ids[-1] + 1) % 128
        raw["data"]["row"]["second"]["tokens"] = [ids]
        if label.endswith("1"):
            ref["rows"][label[0]]["second"]["tokens"] = [ids]
        runner.save(filename, raw)
    monkeypatch.setattr(runner, "trace_ok", lambda detail: True)
    result = runner.assess(tmp_path, "tiny", ref, preliminary=True)
    assert (
        result["evidence_by_pair"]["AB"]
        == result["evidence_by_pair"]["AC"]
        == "unresolved_for_this_pair"
    )
    assert not result["archive_supported"]


def test_different_visible_kv_cannot_identify_attention_as_cause():
    from torch.nn import functional as F

    from benchmarks.ascend_phase2.turn_trace import pack, replay_attention

    rng = torch.Generator().manual_seed(31)
    q, k, v = [torch.randn(1, 2, 4, 8, generator=rng).to(torch.bfloat16) for _ in range(3)]
    full_q = q[:, :, 1:]
    mask = torch.arange(4)[None, :] <= torch.arange(1, 4)[:, None]
    pre = pack(
        q=full_q,
        k=k,
        v=v,
        out=F.scaled_dot_product_attention(full_q, k, v, attn_mask=mask),
        mask=mask,
    )
    pre.update(causal=False, index=0, position=1)
    hist = k[:, :, :2].clone()
    hist[0, 0, 0, 0] += 1
    gen = pack(
        q=full_q[:, :, :1],
        k=hist,
        v=v[:, :, :2],
        out=F.scaled_dot_product_attention(full_q[:, :, :1], hist, v[:, :, :2]),
    )
    gen.update(causal=False, index=0, position=1)
    r = replay_attention({"decode": gen, "prefill": pre}, "cpu")
    assert r["visible_operand_equal"] == {"q": True, "k": False, "v": True}
    assert all(x["full_capture_match"] for x in r["arms"].values())
    assert not r["reproduced"]


def test_result_report_preserves_incomplete_cases(tmp_path):
    from benchmarks.ascend_phase2.turn_diagnose import write_report

    assert not write_report(tmp_path, {"short": {"identity": {}}})
    assert not json.loads((tmp_path / "summary.json").read_text())["archive_supported"]
