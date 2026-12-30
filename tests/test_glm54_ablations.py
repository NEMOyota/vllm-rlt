"""Focused GLM ablations. CPU fixtures only, no model, NPU or network."""

import asyncio
import json
import sys
from collections import Counter
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_report as ar
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import ablation_worker as worker


def test_groups_pins_and_limits():
    assert [t for g in ap.GROUPS for t in ap.select(g)] == list(ap.TOPICS)
    assert ap.select("p0") == ["fcfs", "short", "long"]
    assert sum(len(ap.sessions(t)) for t in ap.P0) == 3
    assert sum(len(ap.sessions(t, isolated=True)) for t in ap.P0) == 7
    for topic in ap.P0:
        assert ap.sessions(topic) == {"resident": ap.TOPICS[topic].arms}
        assert len(set(ap.describe(topic)["pins"].values())) == 1
    assert ap.engine_options("fcfs", "resident")["scheduler_cls"].endswith(".Resident")
    assert ap.engine_options("short", "resident") == ap.engine_options("short", "active")
    assert ap.engine_options("long", "resident") == ap.engine_options("long", "continuation")
    with pytest.raises(ValueError):
        ap.select("full")
    for name, exp in ap.TOPICS.items():
        max_cases = {
            "prompt": 9,
            "overlap": 8,
            "batch": 6,
            "routes": 5,
            "capacity": 15,
            "stock": 5,
            "pure": 14,
            "piecewise": 11,
            "pw_profile": 4,
            "pw_mix": 9,
            "pw_budget": 5,
            "adaptive": 5,
            "p11": 5,
            "p13": 4,
            "p15": 5,
        }
        assert len(exp.cases) <= max_cases.get(name, 3)
        for arm in exp.arms:
            assert len(ap.revision(name, arm)) == 40
            if arm in ("poison", "synthetic"):
                with pytest.raises(ValueError):
                    ap.engine_options(name, arm)
                continue
            sizes = [1, 3, 6, 8, 26, 32] if (name, arm) == ("buckets", "active") else None
            opt = ap.engine_options(name, arm, sizes)
            assert opt["async_scheduling"] and opt["enable_expert_parallel"]
            assert opt["tensor_parallel_size"] == 8 and opt["data_parallel_size"] == 1
            expected = 0.93 if name in ("batch", "mixed") else 0.96
            assert opt["gpu_memory_utilization"] == expected and not opt["enforce_eager"]
            assert "num_gpu_blocks_override" not in opt and "kv_cache_memory_bytes" not in opt
            assert opt["compilation_config"]["decode_cudagraph_capture_request_sizes"] == (
                sizes or plan.SIZES
            )
            assert opt["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert ap.revision("prepared", "control") == ap.BASE
    assert ap.revision("anchors", "control") == ap.PREPARED_BASE
    assert ap.engine_options("fcfs", "active")["scheduler_cls"].endswith(".RunningFirst")
    assert ap.engine_options("chunk", "active")["scheduler_cls"].endswith(".GlmChunkScheduler")
    assert ap.engine_options("long", "continuation")["additional_config"] == {
        "rlt_ascend_prefill_tokens": 2048,
        "rlt_ascend_prefill_chunks": [[2048, 2048]],
    }
    assert not ap.engine_options("moe", "control")["additional_config"][
        "multistream_overlap_shared_expert"
    ]


def graph(kind, size):
    return {f"{kind}/{size}/{s}": 1 for s in measure.STAGES}


@pytest.mark.parametrize(
    "n,size", [(25, 64), (64, 64), (65, 128), (128, 128), (129, 256), (256, 256), (257, None)]
)
def test_short(n, size):
    counts = graph("first", size) if size else {}
    assert run.dispatch("short", "active", n, counts)
    assert run.dispatch("short", "control", n, {})
    assert not run.dispatch("short", "active", n, dict(counts, **{"first/256/core1": 2}))


def test_first_and_continuation_are_distinct():
    first = graph("first", 2048)
    both = first | graph("suffix", 2048)
    assert run.dispatch("long", "first", 4096, first)
    assert run.dispatch("long", "continuation", 4095, first)
    assert run.dispatch("long", "continuation", 4096, both)
    assert not run.dispatch("long", "continuation", 4097, first)
    assert not run.dispatch("long", "continuation", 2047, first)
    assert run.dispatch("long", "continuation", 4096, None) is None
    assert run.delta({"counts": both}, {"counts": first}) is None


def test_rank_evidence_and_width_accounting(tmp_path):
    table = {(NSOp("prelude"), 0, 4): NS(live_rows=10, replays=3)}
    counts = worker._graph_counts(NS(stage_graphs=table), "buckets")
    assert counts == {"live": 10, "padding": 2, "decode/prelude": 3}
    ranks = [dict(rank=i, counts=dict(counts)) for i in range(8)]

    async def rpc(method, args):
        return ranks

    def observe():
        return asyncio.run(
            run.observe(
                NS(collective_rpc=rpc), dict(topic="buckets", arm="active"), tmp_path, "obs"
            )
        )

    assert observe()["counts"] == counts
    ranks[0]["counts"]["padding"] = 3
    assert observe() is None
    ranks.pop()
    assert observe() is None


class NSOp:
    def __init__(self, value):
        self.value = value


def test_calibration_is_disjoint_and_no_redundant_load(monkeypatch, tmp_path):
    natural = [[n] for n in range(256)]
    seen = []

    async def wave(engine, case, prompts, *args):
        seen.extend(prompts)

    async def observe(engine, job, folder, label):
        return {"widths": {"3": 3 if label.endswith("before") else 9}}

    monkeypatch.setattr(run, "run_wave", wave)
    monkeypatch.setattr(run, "observe", observe)
    monkeypatch.setitem(
        sys.modules,
        "vllm_rlt.worker.decode_buckets",
        NS(plan_decode_buckets=lambda sizes, counts: counts),
    )
    assert asyncio.run(run.calibrate(None, tmp_path, {}, {None: natural})) == {3: 6}
    assert seen == natural[192:]
    assert ap.batch(ap.CASES[ap.W7], {None: natural}) == natural[:64]

    def control(sizes):
        return {
            "calibration": {"compilation_config": {"decode_cudagraph_capture_request_sizes": sizes}}
        }

    assert ablate.calibrated(control(plan.SIZES)) == (plan.SIZES, "UNCHANGED_PLAN")
    assert ablate.calibrated(control([1, 2, 2, 4, 8, 32])) == (None, "NO_CALIBRATION")
    assert ablate.calibrated({}) == (None, "NO_CALIBRATION")


class Engine:
    def __init__(self, arm):
        self.arm = arm
        self.calls = Counter()
        self.counts = Counter()

    async def collective_rpc(self, method, args):
        return [dict(rank=i, counts=dict(self.counts)) for i in range(8)]

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        n = len(prompt["prompt_token_ids"])
        self.calls[request_id.rsplit("-", 1)[0]] += 1
        for stage in measure.STAGES:
            self.counts["decode/" + stage] += params.max_tokens - 1
            if self.arm == "active" and n <= 256:
                size = next(s for s in (64, 128, 256) if s >= n)
                self.counts[f"first/{size}/{stage}"] += 1
            if self.arm != "control" and n >= 2048:
                self.counts["first/2048/" + stage] += 1
            if self.arm == "continuation" and n >= 4096:
                self.counts["suffix/2048/" + stage] += 1
        await asyncio.sleep(0)
        m = NS(queued_ts=1, scheduled_ts=2, first_token_ts=4, num_preemptions=0)
        for done in (False, True):
            ids = [int(self.arm == "continuation")] * (params.max_tokens - 1 if done else 1)
            yield NS(
                outputs=[NS(token_ids=ids, finish_reason="length" if done else None)],
                metrics=m,
                finished=done,
            )


@pytest.fixture
def collect(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args):
        return dict(sizes=plan.SIZES, kv_blocks=1000), [123] * 8

    monkeypatch.setattr(measure, "inventory", inventory)

    def launch(arm):
        e = Engine(arm)
        job = dict(topic="long", arm=arm, waves=1, sha=ap.revision("long", arm))
        info = dict(
            **job,
            corpus={"inputs_sha256": "fixture"},
            warnings=[],
            cases={},
            boundaries=[],
            release="PASS",
            exit=0,
        )
        folder = tmp_path / arm
        folder.mkdir()
        prompts = {4096: [[n] * 4096 for n in range(64)]}
        asyncio.run(run.suite(e, folder, job, prompts, info, lambda phase: None))
        assert e.calls[ap.W4 + "-0"] == 8 and e.calls[ap.W4 + "-1"] == 64
        return info

    return launch


def test_long_suite_drift_does_not_abort_and_work_mismatch_is_diagnostic(collect, tmp_path):
    jobs = {a: collect(a) for a in ap.TOPICS["long"].arms}
    assert not any(j["warnings"] for j in jobs.values())
    folder = tmp_path / "long"
    folder.mkdir()
    ablate.save(folder, jobs)
    assert (folder / "feedback.json").stat().st_size <= host.FEEDBACK_LIMIT
    output = json.loads((folder / "feedback.json").read_text())
    first, second = output["pairs"]
    assert first["b"] == second["a"] == "first"
    point = second["cases"][ap.W4]
    assert point["status"] == "MATCHED" and not point["same_outputs"]
    assert point["a"]["groups"]["16-23"][1:] == [1000, 2000]
    b = jobs["continuation"]
    b["cases"][ap.W4]["work"] = ["different"]
    b["runtime"]["kv_blocks"] = 900
    b["cases"][ap.REFILL]["counts"]["suffix/2048/core0"] = 0
    result = ar.compare(jobs["first"], b)["cases"]
    assert result[ap.W4]["status"] == "DIAGNOSTIC"
    assert "different_kv_blocks" in result[ap.W4]["notes"]
    assert "unequal_output_work" in result[ap.W4]["notes"]
    assert "suffix_not_hit" in result[ap.REFILL]["notes"]


def test_early_case_error_keeps_later_cases(monkeypatch, collect):
    original = run.point

    async def partial(engine, folder, job, case, *args):
        if case.key == ap.W3:
            raise measure.CheckFailed("invalid_w_completion")
        return await original(engine, folder, job, case, *args)

    monkeypatch.setattr(run, "point", partial)
    result = collect("control")
    assert result["warnings"] == [ap.W3 + "_incomplete"]
    assert ap.W4 in result["cases"]


@pytest.mark.parametrize(
    "topic,counts",
    [
        ("fcfs", {}),
        ("hidden", {"linked": 1, "consumer_replays": 2, "input_copies": 2}),
        ("anchors", {"snapshot/6": 1}),
        ("prepared", {"prepared_hits": 4}),
        ("moe", {}),
        ("chunk", {}),
        ("buckets", {"padding": 100}),
    ],
)
def test_missing_feature_evidence_is_not_a_win(topic, counts):
    assert ar.verify(
        dict(topic=topic, arm="active", cases={"example": dict(counts=counts)}), "example"
    )


def test_synthetic_only(tmp_path):
    rows = [
        dict(scope="synthetic", separate_calls=56, paired_calls=28, checked_anchors=7, rows=s)
        for s in [(1, 1), (3, 5), (16, 16)]
    ]
    (tmp_path / "engine.log").write_text("private log\n" + "\n".join(map(json.dumps, rows)))
    result = ablate.tensor_results("cdb", tmp_path)
    assert result["checked"] and "private" not in json.dumps(result)
    assert ar.summarize("cdb", dict(synthetic=dict(synthetic=result)))["pairs"] == []
    assert ar.ratios({"tok_s": 2, "ttft50": 6}, {"tok_s": 3, "ttft50": 3}) == dict(
        tok_s=1.5, ttft50=2, ttft95=None, tpot50=None, tpot95=None
    )


def test_fcfs_switch_changes_only_the_glm_policy(tmp_path, monkeypatch):
    import runpy
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Layout:
        prefer_running_core: bool = False
        full_input_admission: bool = False

    class Scheduler:
        def __init__(self, config):
            self.layout = Layout()
            self._priority_policy = False
            self._core_fcfs = False
            self._submissions_by_output_id = {}

        def has_requests(self):
            return False

        def set_pause_state(self, pause_state):
            self.pause_state = pause_state

    monkeypatch.setenv("W_RUN", str(tmp_path))
    monkeypatch.setitem(
        sys.modules, "vllm_rlt.core.async_scheduler", NS(LoopAsyncScheduler=Scheduler)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_rlt.models.glm_loop.config",
        NS(is_glm_loop_text_config=lambda t: t == "glm_loop_text"),
    )
    module = runpy.run_path(str(ablate.ROOT / "experiments/glm54_w/ablation_scheduler.py"))
    config = NS(
        model_config=NS(hf_text_config="glm_loop_text"), parallel_config=NS(data_parallel_size=1)
    )
    for cls, flag in [("Reference", False), ("RunningFirst", True)]:
        scheduler = module[cls](config)
        assert scheduler.layout == Layout(flag)
        assert scheduler._core_fcfs is flag
        assert json.loads((tmp_path / "policy.json").read_bytes()) == dict(
            prefer_running_core=flag, core_fcfs=flag
        )
    scheduler = module["Resident"](config)
    next_policy = tmp_path / "next_policy.json"
    for arm in ("control", "active"):
        (tmp_path / arm).mkdir()
        measure.write(next_policy, dict(arm=arm))
        scheduler.set_pause_state(NS(name="PAUSED_NEW"))
        assert next_policy.exists()
        scheduler.set_pause_state(NS(name="UNPAUSED"))
        assert not next_policy.exists()
        assert scheduler.layout == Layout(arm == "active")
        assert scheduler._core_fcfs is (arm == "active")
        assert json.loads((tmp_path / arm / "policy.json").read_text()) == dict(
            prefer_running_core=arm == "active", core_fcfs=arm == "active"
        )
    scheduler._submissions_by_output_id[1] = True
    measure.write(next_policy, dict(arm="control"))
    with pytest.raises(RuntimeError, match="unsafe_fcfs_transition"):
        scheduler.set_pause_state(NS(name="UNPAUSED"))
    config.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError):
        module["RunningFirst"](config)


@pytest.mark.parametrize("release,expected", [("PASS", 0), ("CHECK_LOCALLY", 1)])
def test_host_checks_release_between_arms(monkeypatch, tmp_path, release, expected):
    monkeypatch.setenv("RLT_SHAREGPT_PATH", str(tmp_path / "local.json"))
    monkeypatch.setattr(ablate, "MOUNT", (tmp_path, tmp_path))
    monkeypatch.setattr(host, "read_sharegpt", lambda *args: [{}] * 256)
    monkeypatch.setattr(host, "container", lambda args: ("identity", "started"))
    monkeypatch.setattr(host, "idle", lambda cid: ({"existing"}, []))
    monkeypatch.setattr(host, "release", lambda *args: (release, []))
    calls = []

    def supervise(cmd, folder):
        assert "W_PLAN=ablation" in cmd and "W_ARM=rlt_tp8" in cmd
        assert str(folder.parents[1] / "repo") in cmd
        calls.append(folder)
        measure.write(
            folder / "progress.json", dict(phase="done", status="REVIEW", warnings=["drift"])
        )
        return 0, []

    monkeypatch.setattr(host, "supervise", supervise)
    for arm in ap.TOPICS["fcfs"].arms:
        folder = tmp_path / "fcfs" / arm / "run/rlt_tp8"
        folder.mkdir(parents=True)
        measure.write(folder / "job.json", dict(topic="fcfs", arm=arm))
    assert ablate.execute(tmp_path, ["fcfs"], isolated=True) == expected
    assert len(calls) == (1 if expected else 2)
    assert (tmp_path / "fcfs/feedback.json").is_file()


def test_resident_p0_one_engine_per_topic(monkeypatch, tmp_path, collect):
    """Run the actual host loop, engine lifecycle, wave driver and reports on CPU."""
    factories, closed, switches = [], [], []

    class ResidentEngine(Engine):
        paused = False

        @classmethod
        def from_engine_args(cls, options):
            assert not cls.paused and len(factories) == len(closed)
            engine = cls(None)
            engine.options = options
            factories.append(engine)
            return engine

        async def pause_generation(self, *, mode, clear_cache):
            assert mode == "wait" and not clear_cache and not self.paused
            self.paused = True

        async def collective_rpc(self, method, args):
            if method != "w_begin_arm":
                assert not self.paused
                return await super().collective_rpc(method, args)
            assert self.paused
            topic, arm = args
            switches.append(args)
            self.arm = arm
            return [
                dict(rank=i, pid=100 + i, arm=arm, allowed={}, residual_states=0, peak_reset=True)
                for i in reversed(range(8))
            ]

        async def resume_generation(self):
            assert self.paused
            self.paused = False
            if self.options.scheduler_cls.endswith(".Resident"):
                command = Path("next_policy.json")
                assert json.loads(command.read_bytes())["arm"] == self.arm
                command.unlink()
                flag = self.arm == "active"
                measure.write(
                    Path(self.arm) / "policy.json", dict(prefer_running_core=flag, core_fcfs=flag)
                )

        def shutdown(self):
            closed.append(self)

    for path, attrs in (
        ("vllm.engine.arg_utils", dict(AsyncEngineArgs=NS)),
        ("vllm.tokenizers", dict(get_tokenizer=lambda *a, **kw: None)),
        ("vllm.v1.engine.async_llm", dict(AsyncLLM=ResidentEngine)),
    ):
        monkeypatch.setitem(sys.modules, path, NS(**attrs))
    prompts = {n: [[1] * n] * 64 for n in (128, 4096)}
    monkeypatch.setattr(measure, "prepare", lambda *a: (prompts, {"inputs_sha256": "p0"}))
    monkeypatch.setattr(measure, "check_plugin", lambda arm: None)
    monkeypatch.setenv("MODEL_DIR", "/unused")
    monkeypatch.setenv("RLT_SHAREGPT_PATH", str(tmp_path / "local.json"))
    monkeypatch.setattr(ablate, "MOUNT", (tmp_path, tmp_path))
    for module in (host, measure):
        monkeypatch.setattr(module, "read_sharegpt", lambda *a: [{}] * 256)
    monkeypatch.setattr(host, "container", lambda args: ("identity", "started"))
    monkeypatch.setattr(host, "idle", lambda cid: ({"existing"}, []))
    monkeypatch.setattr(host, "release", lambda *a: ("PASS", [3400] * 8))

    def supervise(cmd, folder):
        monkeypatch.setenv("W_RUN", str(folder))
        with chdir(folder):
            return run.main(), [63500] * 8

    monkeypatch.setattr(host, "supervise", supervise)
    for topic in ap.P0:
        root = tmp_path / topic / "resident/run/rlt_tp8"
        root.mkdir(parents=True)
        measure.write(
            root / "job.json",
            dict(topic=topic, arm="resident", waves=1, sizes=None, sha=ap.PINS[topic]),
        )
    assert ablate.execute(tmp_path, ap.select("p0")) == 0
    assert len(factories) == 3 and closed == factories
    assert switches == [(t, a) for t in ap.P0 for a in ap.TOPICS[t].arms]
    assert [sum(e.calls.values()) for e in factories] == [224, 196, 405]
    for topic in ap.P0:
        file = tmp_path / topic / "feedback.json"
        assert file.stat().st_size < host.FEEDBACK_LIMIT
        report = json.loads(file.read_bytes())
        assert report["session"]["engine_loads"] == 1
        assert report["session"]["release"] == "PASS"
        assert list(report["arms"]) == list(ap.TOPICS[topic].arms)
        assert len(report["pairs"]) == len(ap.TOPICS[topic].arms) - 1
        for pair in report["pairs"]:
            assert all(r["status"] == "MATCHED" for r in pair["cases"].values())
        for arm in report["arms"]:
            dest = tmp_path / topic / "resident/run/rlt_tp8" / arm
            assert (dest / "result.json").is_file()
            assert (dest / (ap.TOPICS[topic].cases[0] + "-wave1.json")).is_file()


def test_graph_masks_keep_negotiated_sizes_and_static_buffers(monkeypatch):
    resets = []
    monkeypatch.setitem(
        sys.modules, "torch", NS(npu=NS(reset_peak_memory_stats=lambda: resets.append(1)))
    )
    w = worker.AblationWorker()
    w.rank = 0
    graphs = NS(
        exact_prefill_sizes=(2048,),
        chunk_shapes=frozenset({(2048, 2048)}),
        stage_graphs={},
        prefill_graphs={},
        chunk_graphs={},
    )
    cache = (graphs.stage_graphs, graphs.prefill_graphs, graphs.chunk_graphs)
    w.model_runner = NS(
        _pending_loop_output=None,
        _loop_states={"old": {1: True}},
        _draft_states={},
        _loop_input_builder=NS(clear_prepared_batch=lambda: None),
        _loop_cudagraph_manager=graphs,
    )
    control = w.w_begin_arm("long", "control")
    assert control["residual_states"] == 1 and not w.model_runner._loop_states
    assert not graphs.exact_prefill_sizes and not graphs.chunk_shapes
    assert w.w_begin_arm("long", "first")["allowed"] == {"first": [2048], "suffix": []}
    assert w.w_begin_arm("long", "continuation")["allowed"]["suffix"] == [(2048, 2048)]
    assert all(
        a is b
        for a, b in zip(cache, (graphs.stage_graphs, graphs.prefill_graphs, graphs.chunk_graphs))
    )
    assert len(resets) == 3
    w.model_runner._pending_loop_output = object()
    with pytest.raises(RuntimeError, match="undrained"):
        w.w_begin_arm("long", "control")


@pytest.mark.parametrize("failure", ["missing", "mask"])
def test_partial_switch_never_resumes(monkeypatch, tmp_path, failure):
    async def rpc(method, args):
        rows = [dict(rank=i, arm="first", allowed={}) for i in range(8)]
        if failure == "mask":
            rows[5]["allowed"] = {"first": [2048]}
        else:
            rows.pop()
        return rows

    engine = NS(pause_generation=lambda **kw: asyncio.sleep(0), collective_rpc=rpc)
    with pytest.raises(RuntimeError, match="inconsistent_tp_switch"):
        asyncio.run(run.begin_arm(engine, tmp_path, tmp_path, dict(topic="long", arm="first")))
