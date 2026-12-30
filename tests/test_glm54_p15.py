"""Exercise the 114 launcher, actual window selection and TP8 export on CPU."""

import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from experiments.glm54_w import (
    ablate,
    host,
    measure,
    moe_collectives,
    moe_host,
    moe_report,
    moe_run,
    moe_worker,
    p12_worker,
    plan,
    profile_host,
    profile_report,
    v3_memory,
    v71_report,
)
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_run as run
from tests.test_glm54_moe import Engine, resolved, routed
from tests.test_glm54_profile import fixture


def test_four_independent_engines():
    settings = []
    for name in ap.sessions("p15"):
        conf = ap.engine_options("p15", name)
        assert "num_gpu_blocks_override" not in conf and conf["gpu_memory_utilization"] == 0.96
        assert conf["scheduler_cls"] == plan.options("rlt_tp8")["scheduler_cls"]
        extra = conf["additional_config"]
        assert extra["enable_fused_mc2"] == 0
        assert extra["rlt_ascend_piecewise_sizes"] == [128, 256, 512, 1024]
        settings.append((name, extra["multistream_overlap_shared_expert"], ap.P15_ARMS[name].hccl))
    assert settings == [
        ("A", False, ("AIV", 1024)),
        ("B", True, ("AIV", 1024)),
        ("C", False, ("AIV", 512)),
        ("D", True, ("AIV", 512)),
    ]
    assert ap.cases("p15", "A") == (ap.W1, ap.W2, "W3-C4-N8", ap.REFILL, ap.W5)


@pytest.mark.parametrize("mode", ["ops", "full"])
def test_match_before_dispatch_and_verify_after(tmp_path, monkeypatch, mode):
    actions = []

    def execute(step):
        # Mirrors LoopExecution and InputBatch. This flag is unset at window selection.
        assert step.is_uniform_decode is None
        step.is_uniform_decode = True
        step.cudagraph_mode_override = NS(name="FULL")
        return "generated"

    def make(path, actual, *, rank):
        assert path.name == f"decode_r{rank}_{mode}" and actual == mode
        return NS(start=lambda: actions.append("start"), stop=lambda: actions.append("stop"))

    monkeypatch.setattr(p12_worker, "make_profiler", make)
    monkeypatch.setenv("W_RUN", str(tmp_path))
    npu = NS(
        synchronize=lambda: None,
        Event=lambda **kw: NS(record=lambda: None, elapsed_time=lambda e: 1),
    )
    worker = moe_worker.MoEWindow(execute, npu, 5, "decode", (8, (), 0), mode)
    spans = [NS(request_id=str(i), token_start=128, token_count=1, prefill=False) for i in range(8)]

    def group(stage):
        for s in spans:
            s.depth = int(stage == "core1")
        step = NS(
            spans=spans,
            op=NS(value=stage.rstrip("01")),
            prefill_bucket=None,
            is_uniform_decode=None,
            cudagraph_mode_override=None,
        )
        assert worker(step) == "generated"
        return step

    spans[-1].prefill = True  # including a one-token continuation
    group("prelude")
    assert not actions
    spans[-1].prefill = False
    for stage in measure.STAGES:
        step = group(stage)
    result = worker.finish()
    assert actions == ["start", "stop"] and not result["gaps"]
    assert [r["route"] for r in result["stages"]] == ["decode"] * 4
    step.cudagraph_mode_override = NS(name="NONE")
    assert p12_worker.route(step) == "eager"


def test_eager_probe_is_scoped_to_first_decode_and_restores(monkeypatch):
    none = object()
    monkeypatch.setitem(sys.modules, "vllm.config", NS(CUDAGraphMode=NS(NONE=none)))
    layer = NS(ascend_expert_map=torch.tensor([0, -1]))
    layer.quant_method = NS(apply=lambda **kw: True)
    model = NS(modules=lambda: [layer])

    def execute(step):
        return layer.quant_method.apply(layer=layer, topk_ids=torch.tensor([[1], [0]]))

    runner = NS(get_model=lambda: model, _execute_loop_group=execute)
    probe = moe_worker.LoadProbe(128)
    probe.install(runner)
    for pos, prefill, targeted in [
        (0, True, False),
        (128, True, False),
        (128, False, True),
        (129, False, False),
    ]:
        step = NS(
            op=NS(value="core"),
            cudagraph_mode_override=None,
            spans=[NS(prefill=prefill, token_count=1, token_start=pos, depth=1) for _ in range(2)],
        )
        assert runner._execute_loop_group(step)
        assert (step.cudagraph_mode_override is none) == targeted
    result = probe.finish()
    assert runner._execute_loop_group is execute
    assert [r["stage"] for r in result["layers"]] == ["core1"]


def test_expert_skew_per_layer_and_split_cohorts():
    rows = [routed(i) for i in range(8)]
    for r in rows:
        r["layers"] = [
            dict(layer, tokens=4, layer=0, shape=[4, 1], bins=[0, 0, 0, 4, 0, 0, 0, 0])
            for layer in r["layers"]
            for _ in range(2)
        ]
    stage = moe_report.loads(rows, 8)["core0"]
    assert stage["per_rank"] == [0, 0, 0, 8, 0, 0, 0, 0]
    assert stage["worst_rank"] == 3 and stage["worst_rank_ratio"] == 8
    assert stage["hottest_expert"] == 3 and stage["calls"] == 1
    with pytest.raises(ValueError, match="incomplete_cohort"):
        moe_report.loads(rows, 16)


def collective(wait):
    return {
        "Communication Time Info": {
            "Wait Time(ms)": wait,
            "Transit Time(ms)": 1.25,
            "Synchronization Time(ms)": "0.25",
        },
        "Communication Bandwidth Info": {
            "SDMA": {"Transit Size(MB)": 1},
            "RDMA": {"Transit Size(MB)": 2.5},
        },
    }


def test_collective_totals_are_not_launch_or_link_counts():
    data = {
        "step0": {
            "collective": {
                "hcom_allReduce__0@private": collective(2),
                "Total Op Info": collective(2),
            },
            "p2p": {"hcom_send__0": collective(3)},
        },
        "step1": {
            "collective": {
                "HcomAllReduce_1": collective(None),
                "Reduce_Scatter_0": collective("0"),
                "hcom_allGather_1": {},
            }
        },
    }
    assert moe_collectives.rank_stats(data) == {
        "allreduce": [2, 7, 2.5, None, 0.5, None],
        "reducescatter": [1, 3.5, 1.25, 0, 0.25, 0],
        "allgather": [1, None, None, None, None, None],
    }


def test_collective_pairs_require_same_work_and_complete_rank_data(tmp_path):
    profile = dict(product=ap.P15_PIN, rank_order=list(range(8)), arms={})
    for arm in ap.P15_ARMS:
        dec = dict(status="EXPORTED", shape="different" if arm == "B" else "same")
        profile["arms"][arm] = dict(windows=dict(decode=dec))
        traces = tmp_path / arm / "run/rlt_tp8/traces"
        for rank in range(8):
            path = traces / f"decode_r{rank}_ops/r_ascend_pt/ASCEND_PROFILER_OUTPUT"
            path.mkdir(parents=True)
            file = path / "communication.json"
            if arm == "D" and rank == 3:
                file.write_text("{")
                continue
            ops = {"Hcom_AllReduce_1": collective(rank)}
            if arm == "C" and rank == 2:
                ops["Hcom_AllReduce_2"] = collective(0)
            file.write_text(json.dumps({"step": {"collective": ops}}))
    data = moe_collectives.summarize(tmp_path, profile)["windows"]
    decode = data["decode"]
    assert decode["pairs"]["AB"]["gap"] == "different_shape"
    assert decode["arms"]["C"]["gaps"] == ["rank_counts"]
    assert decode["arms"]["D"]["issues"] == {3: "JSONDecodeError"}
    assert decode["arms"]["D"]["by_rank"]["allreduce"][3] is None
    assert decode["pairs"]["AD"]["gap"] == "incomplete_window"
    assert data["prefill"]["arms"]["A"]["issues"][7] == "missing"


class JointEngine(Engine):
    """CPU fake only at the vLLM and trace-writing boundary."""

    async def collective_rpc(self, method, args):
        if method == "w_observe":
            rows = await super().collective_rpc(method, args)
            spec = ap.P15_ARMS[self.arm]
            for row in rows:
                row["moe"] = dict(resolved(spec.treatment), hccl_env=list(map(str, spec.hccl)))
            return rows
        if method == "w_load_start":
            self.loading_decode = bool(args)
        if method == "w_load_end" and self.loading_decode:
            return [routed(i) for i in range(8)]
        if method == "w_p12_arm":
            label, _, mode = args
            for i in range(8):
                path = self.folder / "traces" / f"{label}_r{i}_{mode}"
                output = fixture(path)
                meta = output.parent / "profiler_info_0.json"
                info = json.loads(meta.read_text())
                # Rank 7 is mislabeled in one export. Do not discard A's timing or skip B-D.
                info["rank_id"] = 0 if (self.arm, label, i) == ("A", "decode", 7) else i
                meta.write_text(json.dumps(info))
                (output / "kernel_details.csv").write_text(
                    "Type,Start Time(us),Duration(us)\nHcomAllGather,0,80\n"
                    "GroupedMatMul,30,110\nSharedExpert,110,80\n"
                )
                wait = i + int(self.arm in ("B", "D"))
                ops = {"hcom_allGather__0@local": collective(wait if mode == "ops" else 99)}
                if self.arm == "D":
                    ops["hcom_allGather__1@local"] = collective(wait)
                (output / "communication.json").write_text(
                    json.dumps({"step": {"collective": ops}})
                )
            args = (label.removesuffix("_full"), *args[1:])
        return await super().collective_rpc(method, args)


def test_complete_host_loop_survives_rank_gap(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )
    monkeypatch.setattr(ablate, "MOUNT", (tmp_path, tmp_path))
    monkeypatch.setenv("RLT_SHAREGPT_PATH", str(tmp_path / "no-corpus"))
    monkeypatch.setattr(moe_run, "RESERVE_GIB", 0)
    monkeypatch.setattr(v71_report, "RESERVE_GIB", 0)
    monkeypatch.setattr(moe_host, "probe", lambda cid: dict(shared=True))
    monkeypatch.setattr(host, "container", lambda args: ("cid", "start"))
    monkeypatch.setattr(host, "idle", lambda cid: ({5}, []))
    monkeypatch.setattr(host, "release", lambda *args: ("PASS", []))
    monkeypatch.setattr(
        v3_memory, "summarize", lambda *args, **kwargs: dict(status="NO_OOM_OBSERVED")
    )
    monkeypatch.setattr(
        profile_host,
        "export_one",
        lambda cid, f, label: profile_report.check_trace(f / "traces" / label),
    )
    for name in ap.TOPICS["p15"].arms:
        dest = tmp_path / "p15" / name / "run/rlt_tp8"
        dest.mkdir(parents=True)
        measure.write(
            dest / "job.json", dict(topic="p15", arm=name, waves=1, sha=ap.P15_PIN, sizes=None)
        )

    async def inventory(engine, *args, **kw):
        blocks = 1039 - int(ap.P15_ARMS[engine.arm].treatment == "shared")
        return dict(sizes=plan.SIZES, utilization=0.96, kv_blocks=blocks, kv_tokens=blocks * 63), [
            59000
        ] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    started = []

    def supervise(cmd, folder, **kw):
        job = json.loads((folder / "job.json").read_bytes())
        arm = job["arm"]
        started.append(arm)
        assert "HCCL_OP_EXPANSION_MODE=AIV" in cmd
        assert f"HCCL_BUFFSIZE={ap.P15_ARMS[arm].hccl[1]}" in cmd
        engine = JointEngine("p15", folder)
        engine.arm = arm
        prompts, corpus = run.prepare_prompts(
            NS(encode=lambda text, **kw: [1, 2]), tmp_path / "absent", "p15"
        )
        info = dict(**job, corpus=corpus, engine_loads=1, cases={}, warnings=[], boundaries=[])
        asyncio.run(run.suite(engine, folder, job, prompts, info, lambda phase: None))
        assert len(info["cases"]) == 5 and not info["warnings"]
        measure.write(folder / "benchmark.json", info)
        asyncio.run(moe_run.profile_suite(engine, folder, job, prompts))
        measure.write(folder / "progress.json", dict(info, status="COLLECTED", phase="done"))
        return 0, [64000] * 8

    monkeypatch.setattr(host, "supervise", supervise)
    assert ablate.execute(tmp_path, ["p15"]) == 0
    assert started == list("ABCD")
    root = tmp_path / "p15"
    report = json.loads((root / "feedback.json").read_bytes())
    assert report["engine_loads"] == 4 and report["status"] == "COLLECTED"
    assert len(report["pairs"]) == 5 and set(report["verified_cases"].values()) == {5}
    pairs = {(p["a"], p["b"]): p["cases"][ap.W2] for p in report["pairs"]}
    assert pairs["A", "C"]["status"] == "MATCHED" and pairs["A", "C"]["same_outputs"] is False
    assert "different_kv_blocks" in pairs["A", "B"]["gaps"]
    data = json.loads((root / "profile.json").read_bytes())
    assert data["status"] == "REVIEW"
    assert data["arms"]["A"]["windows"]["decode"]["failed"] == {"7": ["rank"]}
    for arm in "BCD":
        result = data["arms"][arm]
        assert result["status"] == "EXPORTED"
        assert result["windows"]["prefill_full"]["same_shape_as_ops"]
        assert result["windows"]["decode"]["named_union_ms"]["allgather"] == [0.08] * 8
        assert result["windows"]["decode"]["shared_gmm_overlap_ms"] == [0.03] * 8
        assert result["decode_assignments"]["prelude"]["per_rank"] == [1] * 8
    assert (root / "feedback.json").stat().st_size < host.FEEDBACK_LIMIT
    assert (root / "profile.json").stat().st_size < 50_000
    # A's rank 7 must be dropped both before and after JSON converts keys to strings.
    output = (root / "collectives.json").read_bytes()
    assert len(output) < 50_000 and b"@local" not in output
    windows = json.loads(output)["windows"]
    assert windows["decode"]["arms"]["A"]["issues"] == {"7": "rank_export"}
    assert windows["decode"]["pairs"]["AB"]["gap"] == "incomplete_window"
    assert windows["prefill"]["pairs"]["AB"]["delta_median"]["allgather"] == [0, 0, 0, 1, 0, 1]
    delta = windows["decode"]["pairs"]["CD"]["delta_median"]["allgather"]
    assert delta == [1, 3.5, 1.25, 5.5, 0.25, 1]
    offline = subprocess.check_output(
        [sys.executable, "-m", "experiments.glm54_w.moe_collectives", str(tmp_path)]
    )
    assert json.loads(offline) == json.loads(output)
