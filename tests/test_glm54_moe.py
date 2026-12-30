"""P13-P15 control paths, CPU only. No framework installation or device required."""

import asyncio
import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from experiments.glm54_w import (
    ablate,
    comm_host,
    hccl_bench,
    host,
    measure,
    moe_host,
    moe_probe,
    moe_run,
    moe_worker,
    plan,
    v71_report,
)
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import (
    moe_report as mr,
)
from tests.test_glm54_v2 import FakeEngine


def test_native_settings_and_probe(tmp_path):
    expected = {"control": (False, 0), "shared": (True, 0), "mega": (False, 2)}
    assert ap.sessions("p13") == {x: (x,) for x in expected}
    for name, flags in expected.items():
        cfg = ap.engine_options("p13", name)
        assert cfg["scheduler_cls"] == plan.options("rlt_tp8")["scheduler_cls"]
        opt = cfg["additional_config"]
        assert (opt["multistream_overlap_shared_expert"], opt["enable_fused_mc2"]) == flags
        assert opt["rlt_ascend_piecewise_sizes"] == [128, 256, 512, 1024]
        assert len(opt["rlt_ascend_prefill_layouts"]) == 3
        assert opt["rlt_ascend_prefill_buckets"] == [64, 128, 256, 512, 1024]
    assert not moe_probe.inspect(tmp_path, True)["mega"]
    (tmp_path / "ascend_config.py").write_text(
        "enable_fused_mc2 multistream_overlap_shared_expert _megamoe_supported"
    )
    (tmp_path / "ascend_forward_context.py").write_text("use_mega_moe FUSED_MC2")
    assert moe_probe.inspect(tmp_path, True)["mega"]
    assert not moe_probe.inspect(tmp_path, False)["mega"]


def resolved(arm):
    return dict(
        policy="fcfs",
        prefer_running_core=True,
        shared_modules=3,
        multistream_modules=3 if arm == "shared" else 0,
        multistream_overlap_shared_expert=arm == "shared",
        _megamoe_supported=arm == "mega",
        enable_fused_mc2=int(arm == "mega"),
    )


@pytest.mark.parametrize("selected,valid", [(True, True), (False, False), (None, False)])
def test_mega_requires_full_decode_replay(selected, valid):
    rows = [
        dict(op=op, depth=d, size=4, replays=2, moe_comm_type="FUSED_MC2", use_mega_moe=selected)
        for op, d in [("prelude", 0), ("core", 0), ("core", 1), ("coda", 0)]
    ]
    manager = NS(stage_replay_stats=lambda prefill=False: rows, piecewise_replay_stats=lambda: rows)
    job = dict(arm="mega", moe=resolved("mega"))

    def verified():
        return mr.activation(job, mr.replay(moe_worker.route_counts(manager))) == "verified"

    assert verified() == valid
    rows[-1]["replays"] = 0
    assert not verified()


def routed(rank, tokens=8, split=False):
    n = tokens // 8 if split else tokens
    layers = [
        dict(
            stage=s,
            shape=[n, 1],
            bins=[int(i == rank) if split else n // 8 for i in range(8)],
            owned=[rank],
        )
        for s in mr.STAGES
    ]
    return dict(rank=rank, gaps=[], layers=layers, expected_calls=4)


@pytest.mark.parametrize("split", [True, False])
def test_load_once_per_token_and_unique_owner(split):
    rows = [routed(i, split=split) for i in range(8)]
    assert mr.loads(rows, 8)["core1"]["per_rank"] == [1] * 8
    rows[-1]["layers"][0]["owned"] = [0]
    with pytest.raises(ValueError, match="ownership"):
        mr.loads(rows, 8)
    rows.pop()
    with pytest.raises(ValueError, match="rank"):
        mr.loads(rows, 8)


def test_probe_restores_router_and_records_both_depths():
    ids = torch.tensor([[1, 2], [3, 1]])
    model = NS(ascend_expert_map=torch.tensor([-1, 0, -1, 1]))
    model.quant_method = NS(apply=lambda **kw: (kw["x"], kw["topk_ids"]))
    model.modules = lambda: [model, model]
    runner = NS(
        get_model=lambda: model,
        _execute_loop_group=lambda step: model.quant_method.apply(layer=model, x=5, topk_ids=ids),
    )
    original = model.quant_method.apply
    probe = moe_worker.LoadProbe()
    probe.install(runner)
    for d in (0, 1):
        step = NS(op=NS(value="core"), spans=[NS(depth=d, token_count=len(ids))])
        assert runner._execute_loop_group(step)[1] is ids
    ids.zero_()
    result = probe.finish()
    assert model.quant_method.apply is original
    assert [row["stage"] for row in result["layers"]] == ["core0", "core1"]
    assert result["layers"][0]["bins"] == [0, 2, 1, 1]
    assert result["layers"][0]["owned"] == [1, 3]


class Engine(FakeEngine):
    def decode(self):
        super().decode()
        for stage in mr.STAGES:
            path = "mega" if self.arm == "mega" else "ALLGATHER"
            self.counts[f"moe/decode/8/{path}/{stage}"] += 1

    async def collective_rpc(self, method, args):
        if method == "w_observe":
            return [
                dict(r, moe=resolved(self.arm)) for r in await super().collective_rpc(method, args)
            ]
        assert (self.folder / "benchmark.json").exists()
        if method == "w_load_start":
            return list(range(8))
        if method == "w_load_end":
            return [routed(i, 2048) for i in range(8)]
        if method == "w_p12_arm":
            self.label = args[0]
            return list(range(8))
        assert method == "w_p12_finish"
        route = "decode" if self.label == "decode" else "eager"
        stages = [
            dict(
                stage=s,
                spans=[[route == "eager", 0, 1]],
                target=True,
                route=route,
                stream_ms=2.0,
                host_ms=1.0,
            )
            for s in mr.STAGES
        ]
        return [dict(rank=i, stages=stages, gaps=[]) for i in range(8)]


def test_whole_p13_untimed_profiles_and_drift(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )
    monkeypatch.setattr(moe_run, "RESERVE_GIB", 0)

    async def inventory(*args, **kwargs):
        return dict(
            sizes=plan.SIZES,
            utilization=0.96,
            async_scheduling=True,
            kv_tokens=65503,
            kv_blocks=1039,
        ), [59450] * 8

    monkeypatch.setattr(measure, "inventory", inventory)

    def export(cid, folder, label, window):
        assert window["route_verified"]
        return dict(window, status="EXPORTED", kernels=dict(rows=5, mega_named_rows=2))

    monkeypatch.setattr(v71_report, "export_window", export)
    prompts, corpus = run.prepare_prompts(
        NS(encode=lambda x, **k: list(range(len(x)))), tmp_path / "missing", "p13"
    )
    assert corpus["source"] == "synthetic_fixed"
    jobs = {}
    for arm in ap.TOPICS["p13"].arms:
        root = tmp_path / "p13" / arm
        folder = root / "run/rlt_tp8"
        folder.mkdir(parents=True)
        engine = Engine("p13", folder)
        engine.arm = arm
        job = dict(topic="p13", arm=arm, waves=1, sha=ap.P13_PIN)
        info = jobs[arm] = dict(
            **job,
            status="COLLECTED",
            corpus=corpus,
            engine_loads=1,
            cases={},
            warnings=[],
            boundaries=[],
            exit=0,
            hccl=moe_host.DEFAULT,
            hbm=dict(status="NO_OOM_OBSERVED"),
            release="PASS",
        )
        asyncio.run(run.suite(engine, folder, job, prompts, info, lambda phase: None))
        assert not info["warnings"]
        assert len(info["cases"]) == 4
        measure.write(folder / "benchmark.json", info)
        asyncio.run(moe_run.profile_suite(engine, folder, job, prompts))
        profile = moe_host.export("container", root)
        assert profile["status"] == "EXPORTED"
        assert profile["windows"]["decode"]["mega_named_rows"] == [2] * 8
        assert len(list((folder / "profile").glob("*_ops.json"))) == 16
        ablate.save(root.parent, jobs)
    summary = json.loads((tmp_path / "p13/feedback.json").read_bytes())
    assert summary["status"] == "COLLECTED"
    assert len(summary["pairs"]) == 2
    for pair in summary["pairs"]:
        assert pair["repeat_cross"]["changed"] > 0
        for case in pair["cases"].values():
            assert case["status"] == "MATCHED" and not case["same_outputs"] and case["same_first"]
    jobs["mega"]["moe"]["multistream_overlap_shared_expert"] = True
    assert mr.summarize(jobs)["pairs"][1]["cases"][ap.W1]["status"] == "DIAGNOSTIC"


def test_moe_unknown_skips_optional_arm_without_invalidating_previous(tmp_path, monkeypatch):
    folder = tmp_path / "p13"
    for arm in ap.TOPICS["p13"].arms:
        path = folder / arm / "run/rlt_tp8"
        path.mkdir(parents=True)
        measure.write(path / "job.json", dict(topic="p13", arm=arm, sha=ap.P13_PIN, waves=1))
    monkeypatch.setattr(host, "idle", lambda cid: ({33}, []))
    monkeypatch.setattr(host, "container", lambda args: ("cid", "started"))
    monkeypatch.setattr(host, "release", lambda *args: ("PASS", []))
    monkeypatch.setattr(moe_host, "probe", lambda cid: dict(shared=True, mega=False))
    monkeypatch.setattr(moe_host, "export", lambda *args: (_ for _ in ()).throw(ValueError()))
    launched = []

    def run_session(args, identity, root, job):
        launched.append(job["arm"])
        job.update(release="PASS", exit=0, engine_loads=1, status="COLLECTED")
        return job

    monkeypatch.setattr(ablate, "run_session", run_session)
    assert moe_host.execute(tmp_path, NS(), ("cid", "started")) == 0
    assert launched == ["control", "shared"]
    feedback = json.loads((folder / "feedback.json").read_bytes())
    assert feedback["arms"]["mega"]["status"] == "SKIPPED" and feedback["status"] == "REVIEW"


def test_hccl_and_joint_require_observed_results(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"text_config":{"hidden_size":6144}}')
    assert comm_host.hidden_size(config) == 6144
    rows = [
        dict(
            rank=i,
            mode="AIV",
            mib=512,
            hidden=6144,
            data={k: dict(checked=True, us=[i + 1.0] * hccl_bench.SAMPLES) for k in comm_host.KEYS},
        )
        for i in range(8)
    ]
    case = comm_host.reduce_ranks(rows, ("AIV", 512), 6144)
    assert case["us"]["all_reduce/1"] == [8.0, 8.0]
    rows[2]["data"]["all_reduce/1"]["checked"] = False
    assert comm_host.reduce_ranks(rows, ("AIV", 512), 6144)["status"] == "REVIEW"
    with pytest.raises(ValueError):
        comm_host.reduce_ranks(rows[:-1], ("AIV", 512), 6144)
    choice = "aiv512"
    bench = dict(
        product=ap.P13_PIN,
        arms=dict(
            shared=dict(
                loads=1,
                exit=0,
                release="PASS",
                hccl=moe_host.DEFAULT,
                hbm=dict(status="NO_OOM_OBSERVED"),
                cases={ap.W1: dict(activation="verified")},
            )
        ),
    )
    micro = dict(
        hidden=6144,
        ranks=8,
        cases={
            k: dict(case, exit=0, release="PASS", config=comm_host.HCCL[k])
            for k in (comm_host.BASELINE, choice)
        },
    )
    assert comm_host.select(bench, micro, "shared", choice, 6144)["hccl"] == ("AIV", 512)
    bench["arms"]["shared"]["cases"][ap.W1]["activation"] = "unverified"
    with pytest.raises(SystemExit, match="no_activation"):
        comm_host.select(bench, micro, "shared", choice, 6144)


@pytest.mark.parametrize("op", hccl_bench.OPS)
def test_payload_check_is_sensitive_to_corruption(op):
    src, dst = hccl_bench.inputs(torch, op, 0, 8, 16, 32, "cpu")
    if op in ("all_reduce", "reduce_scatter"):
        dst.fill_(36)
    else:
        for i, chunk in enumerate(dst.chunk(8)):
            chunk.fill_(i + 1)
    assert hccl_bench.check_output(torch, op, dst, 8)
    dst[0, 0] = -1
    assert not hccl_bench.check_output(torch, op, dst, 8)


def test_p14_scans_six_fresh_groups_after_an_incomplete_result(tmp_path, monkeypatch):
    def supervise(cmd, folder, sample_s):
        assert "hccl_bench.py" in cmd and "MODEL_DIR" not in str(cmd)
        mode, mib = comm_host.HCCL[folder.name]
        assert f"HCCL_BUFFSIZE={mib}" in cmd and f"HCCL_OP_EXPANSION_MODE={mode}" in cmd
        assert (folder / "hccl_bench.py").is_file()
        if folder.name == "aiv512":
            return 1, []
        for rank in range(8):
            measure.write(
                folder / f"rank{rank}.json",
                dict(
                    rank=rank,
                    mode=mode,
                    mib=mib,
                    hidden=64,
                    data={
                        key: dict(checked=True, us=[11.0] * hccl_bench.SAMPLES)
                        for key in comm_host.KEYS
                    },
                ),
            )
        return 0, [5000] * 8

    monkeypatch.setattr(comm_host, "MOUNT", (tmp_path, tmp_path))
    monkeypatch.setattr(comm_host, "inside", lambda p: p)
    monkeypatch.setattr(host, "supervise", supervise)
    monkeypatch.setattr(host, "idle", lambda cid: ({4}, []))
    monkeypatch.setattr(host, "container", lambda args: ("cid", "start"))
    monkeypatch.setattr(host, "release", lambda *args: ("PASS", []))
    monkeypatch.setattr(ablate, "git", lambda *args: "cpu")
    (tmp_path / "config.json").write_text('{"hidden_size":64}')
    assert comm_host.p14(tmp_path, NS(model=tmp_path), ("cid", "start")) == 0
    result = json.loads((tmp_path / "p14/feedback.json").read_bytes())
    assert result["status"] == "REVIEW" and len(result["cases"]) == 6
    assert result["cases"]["aiv512"]["status"] == "REVIEW"
    assert result["cases"]["host256"]["status"] == "COLLECTED"
    assert (tmp_path / "p14/feedback.json").stat().st_size < host.FEEDBACK_LIMIT


def test_joint_changes_only_environment(tmp_path, monkeypatch):
    for name in ("control", "candidate"):
        folder = tmp_path / "p15" / name / "run/rlt_tp8"
        folder.mkdir(parents=True)
        measure.write(folder / "job.json", dict(topic="p13", arm=name, sha=ap.P13_PIN, waves=1))
    identity = ("cid", "started")
    monkeypatch.setattr(host, "idle", lambda cid: ({5}, []))
    monkeypatch.setattr(moe_host, "probe", lambda cid: dict(shared=True))
    seen = []

    def run_session(args, identity, root, job):
        assert job["treatment"] == "shared" and job["joint"]
        opts = ap.engine_options(job["topic"], job["treatment"])
        assert opts["additional_config"]["multistream_overlap_shared_expert"]
        seen.append((args.hccl_mode, args.hccl_mib))
        job.update(release="PASS", exit=0, engine_loads=1, status="COLLECTED")
        return job

    monkeypatch.setattr(ablate, "run_session", run_session)
    assert (
        moe_host.execute(
            tmp_path, NS(), identity, joint=dict(treatment="shared", hccl=("HOST", 256))
        )
        == 0
    )
    assert seen == [moe_host.DEFAULT, ("HOST", 256)]
    result = json.loads((tmp_path / "p15/feedback.json").read_bytes())
    assert result["topic"] == "p15" and result["engine_loads"] == 2


def test_kernel_marker_is_not_inferred_from_collectives(tmp_path):
    csv = tmp_path / "kernel_details.csv"
    csv.write_text(
        "Type,Start Time(us),Duration(us)\nHcomAllReduce,0,60\n"
        "GroupedMatMul,25,100\nMegaMoe,120,10\n"
    )
    stats = v71_report.kernels(csv)
    assert stats["mega_named_rows"] == 1
    assert stats["collective_union_ms"] == 0.06
    assert stats["collective_overlap_ms"] == 0.035
    assert stats["gmm_collective_overlap_ms"] == 0.035
    csv.write_text("Type,Start Time(us),Duration(us)\nHcomAllReduce,0,60\nMegaMoe,25,100\n")
    assert v71_report.kernels(csv)["gmm_collective_overlap_ms"] is None
