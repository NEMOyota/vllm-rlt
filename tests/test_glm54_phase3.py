"""Exercise the actual Phase 3 drivers with a CPU stream and private synthetic archives."""

import hashlib
import json
import sys
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import (
    historical,
    host,
    measure,
    memory,
    phase3,
    phase3_worker,
    plan,
    profile_host,
    profile_run,
    report,
)
from tests.test_glm54_profile import Engine


def test_phase3_plan():
    cfg = plan.phase3_options()
    assert cfg["gpu_memory_utilization"] == 0.96
    assert "num_gpu_blocks_override" not in cfg and "kv_cache_memory_bytes" not in cfg
    assert cfg["async_scheduling"] and cfg["data_parallel_size"] == 1
    assert cfg["tensor_parallel_size"] == 8 and cfg["enable_expert_parallel"]
    layouts = plan.phase3_layouts()
    assert len({row[:3] for row in layouts}) == len(layouts) == 8
    assert (512, 4, 0, 256) in layouts and all(r[1] < 16 for r in layouts)
    assert [r[0] for r in layouts if r[1] == 1] == [64, 128, 256, 512, 1024]
    assert all(r[2] == 0 for r in layouts)
    assert cfg["max_num_batched_tokens"] == 2048
    if plan.VARIANT == "D":
        assert cfg["scheduler_cls"] == "experiments.glm54_w.fixed_window.MidGraphScheduler"
        assert plan.SCHEDULE_LIMIT == 1536
        assert plan.PIECEWISE == (128, 256, 512, 1024, 1536)
    else:
        assert cfg["scheduler_cls"] == "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
        assert plan.SCHEDULE_LIMIT == 2048
        assert plan.PIECEWISE == (128, 256, 512, 1024)
    assert cfg["additional_config"]["rlt_ascend_piecewise_sizes"] == list(plan.PIECEWISE)
    assert plan.PREFILL_WINDOW == 8192
    assert plan.PLANS["full"] == (plan.REQUIRED, 3)
    assert cfg["additional_config"]["rlt_ascend_prefill_row_padding"] is True
    assert cfg["compilation_config"]["decode_cudagraph_capture_request_sizes"] == [
        1,
        2,
        4,
        8,
        16,
        32,
    ]
    assert json.loads(json.dumps(cfg)) == cfg


def ranks(count, short=0):
    stages = dict.fromkeys(measure.STAGES, count)
    layouts = plan.phase3_layouts()
    proof = dict(
        dispatch=["NONE"] * 4,
        graph_config="FULL_DECODE_ONLY",
        model_mode="FULL_DECODE_ONLY",
        graphs=24,
        prefill_graphs=32,
        padded_layouts=sorted(plan.layout_key(r) for r in layouts if r[1] > 1),
        piecewise_sizes=list(plan.PIECEWISE),
        piecewise_graphs=4 * len(plan.PIECEWISE),
        attention_breaks=True,
        piecewise={plan.piecewise_key(w): dict.fromkeys(measure.STAGES, 0) for w in plan.PIECEWISE},
        policy="fcfs",
        prefer_running_core=True,
        layouts=[list(r) if len(r) == 4 else [*r, None] for r in layouts],
        prefill={
            plan.layout_key(r[:3]): dict.fromkeys(measure.STAGES, short if r[0] == 128 else 0)
            for r in layouts
        },
    )
    return [
        dict(
            rank=i,
            topology=[8, 8, 1],
            runner="LoopNPUModelRunner",
            backbone="vllm_rlt.models.glm_loop.npu_model.LoopGlmModel",
            rlt=True,
            async_scheduling=True,
            async_depth=2,
            max_len=4224,
            max_seqs=32,
            budget=2048,
            chunked=True,
            prefix=False,
            kv_dtype="int8",
            quantization="ascend",
            dtype="torch.bfloat16",
            mode="FULL_DECODE_ONLY",
            sizes=plan.SIZES,
            override=None,
            fixed_bytes=None,
            utilization=0.96,
            kv_blocks=1039,
            kv_tokens=65503,
            peak_mib=59000 + i,
            attention=["SFA"],
            replays=stages,
            backend_evidence=proof,
        )
        for i in range(8)
    ]


def test_graph_proof_and_missing_counter():
    row = ranks(0)[0]
    layouts = plan.phase3_layouts()
    assert phase3_worker.verified(row, layouts)
    proof = row["backend_evidence"]
    keys = phase3_worker.replay_keys(layouts)["prefill"]
    assert phase3_worker.replay_delta(proof, proof, "prefill", keys) == {}
    proof["prefill_graphs"] -= 1
    assert not phase3_worker.verified(row, layouts)
    proof["prefill"].popitem()
    assert phase3_worker.replay_delta(proof, proof, "prefill", keys) is None


def simulate(tmp_path, monkeypatch, fail=None):
    """Mock only external runtime, deployment and device I/O. Time real request waves."""
    work = tmp_path / "p3-optimized.test"
    work.mkdir(mode=0o700)
    repo = work / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("")
    events = []
    folder = work / "run/rlt_tp8"

    class Resident(Engine):
        engine_core = property(lambda self: self)

        @classmethod
        def from_engine_args(cls, args):
            assert args.worker_extension_cls.endswith("phase3_worker.Phase3Worker")
            events.append("load")
            return cls()

        async def call_utility_all_async(self, method, rpc, *args):
            assert rpc == "w_snapshot"
            rows = ranks(self.replays, sum(n == 128 for n, _, _ in self.calls))
            if fail == "counter" and len(self.calls) == plan.WARMUPS:
                # One lost observation after warmup may affect only this case.
                rows[7]["backend_evidence"] = dict(rows[7]["backend_evidence"], piecewise=None)
            return [rows]

        async def collective_rpc(self, method, args=()):
            if method == "w_profile_begin":
                label, _ = args
                assert len(json.loads((folder / "benchmark.json").read_bytes())["cases"]) == 14
                assert len((folder / "waves.jsonl").read_bytes().splitlines()) == 56
                events.append(label)
                if fail == "profiler":
                    raise RuntimeError("profile session unavailable")
                (folder / "traces" / label).mkdir(parents=True)
            return await super().collective_rpc(method, args)

        def shutdown(self):
            assert len({item[-1] for item in self.calls}) == len(self.calls)
            events.append("shutdown")

    def prepare(dest):
        manifest = dict(
            harness="test",
            product=plan.PRODUCT,
            options=plan.phase3_options(),
            source_sha256=phase3.source_digest(repo),
        )
        measure.write(dest / "manifest.json", manifest)
        return manifest

    def supervise(cmd, dest, *, sample_s):
        assert sample_s == memory.SAMPLE_S
        assert "W_PHASE3_VARIANT=" + plan.VARIANT in cmd
        assert "W_ARM=rlt_tp8" in cmd and "W_PLAN=full" in cmd
        assert cmd[-1].endswith("/tools/experiments/glm54_w/bootstrap.py")
        (repo / "runtime").mkdir()
        (repo / "runtime/runtime_config.json").write_text("{}")
        return measure.main(), [64100] * 8

    def export(cid, dest, label):
        assert "release" in events
        events.append("export_" + label)
        if fail == "export" and label == "W1_ops":
            raise OSError("tool failed")
        return dict(status="EXPORTED")

    monkeypatch.chdir(repo)
    monkeypatch.setattr(phase3, "BASE", tmp_path)
    monkeypatch.setattr(phase3, "MOUNT", (tmp_path, tmp_path))
    monkeypatch.setattr(phase3, "prepare", prepare)
    monkeypatch.setattr(phase3, "RESERVE_GIB", 0)
    monkeypatch.setattr(profile_run, "RESERVE_GIB", 0)
    monkeypatch.setattr(profile_host, "export_one", export)
    monkeypatch.setattr(host, "container", lambda args: ("cid", "startup"))
    monkeypatch.setattr(host, "idle", lambda cid: ({"pid"}, [3500] * 8))
    monkeypatch.setattr(host, "supervise", supervise)
    monkeypatch.setattr(
        host, "release", lambda *args: events.append("release") or ("PASS", [3500] * 8)
    )
    for key, value in dict(
        MODEL_DIR="model",
        W_ARM="rlt_tp8",
        W_PLAN="full",
        W_RUN=str(folder),
        RLT_SHAREGPT_PATH=str(tmp_path / "local.json"),
    ).items():
        monkeypatch.setenv(key, value)
    tokenizer = NS(encode=lambda text, **kw: [7, 42, 5])
    for key, value in {
        "vllm": NS(SamplingParams=NS),
        "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta")),
        "vllm.engine.arg_utils": NS(AsyncEngineArgs=NS),
        "vllm.tokenizers": NS(get_tokenizer=lambda *args, **kw: tokenizer),
        "vllm.v1.engine.async_llm": NS(AsyncLLM=Resident),
    }.items():
        monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setattr(measure, "check_plugin", lambda arm: None)
    rows = [dict(conversations=[{"from": "human", "value": "private_input"}])] * 256
    monkeypatch.setattr(measure, "read_sharegpt", lambda *args: rows)
    rc = phase3.run(work, tmp_path / "local.json")
    assert rc == {None: 0, "profiler": 1, "export": 2, "counter": 0}[fail]
    assert events.count("load") == 1 and events[-1] == "release"
    summary = json.loads((work / "run/summary.json").read_bytes())
    assert summary["status"] == "COLLECTED" and summary["source_unchanged"]
    assert summary["jobs"]["rlt_tp8"]["verified_graph_ranks"] == list(range(8))
    assert (work / "run/three-way.md").is_file()
    return work, events


@pytest.mark.parametrize("fail", [None, "profiler", "export"])
def test_profile_follows_all_waves(tmp_path, monkeypatch, fail):
    work, events = simulate(tmp_path, monkeypatch, fail)
    profile = json.loads((work / "run/profile.json").read_bytes())
    assert profile["status"] == ("EXPORTED" if not fail else "REVIEW")
    assert profile["post_export_release"] == "PASS"
    if fail != "profiler":
        labels = ["W1_ops", "W1_full", "W3_ops", "W3_full"]
        captures = profile["run"]["captures"]
        assert captures["W1_ops"]["prefill"] == {"prefill/128x1d0": [1] * 4}
        assert captures["W3_full"]["prefill"] == {}
        assert events == [
            "load",
            *labels,
            "shutdown",
            "release",
            *("export_" + k for k in labels),
            "release",
        ]
        assert len(profile["run"]["refill_diagnostic"]["by_index"]) == 32
    result = json.loads((work / "run/three-way.json").read_bytes())
    assert len(result["replays"]) == 14
    assert result["replays"]["W1-C1-N8"]["prefill"] == {"prefill/128x1d0": [24] * 4}
    assert result["replays"]["W1-C1-N8"]["piecewise"] == {}
    assert len(result["intervals"]) == 14
    assert result["intervals"]["W1-C1-N8"]["kind"] == "event_gap"
    assert result["status"] == "PARTIAL" and len(result["metrics"]["optimized"]) == 14


def test_profile_peak_excludes_benchmark(tmp_path):
    assert memory.profile_hbm(tmp_path)["sampled_peak_mib"] is None
    rows = [
        dict(profiling=False, hbm_mib=[65500] * 8),
        dict(profiling=True, hbm_mib=[64000] * 8),
        dict(profiling=True, hbm_mib=[63000, 65000] * 4),
    ]
    (tmp_path / "heartbeat.jsonl").write_text("\n".join(map(json.dumps, rows)))
    profile = memory.profile_hbm(tmp_path)
    assert profile["sampled_min_free_mib"] == 536 and profile["samples"] == 2
    assert profile["sampled_peak_mib"] == [64000, 65000] * 4


def test_offline_three_way(tmp_path, monkeypatch):
    work, _ = simulate(tmp_path, monkeypatch)
    raw = (work / "run/rlt_tp8/waves.jsonl").read_bytes()
    for key, ref in historical.REFERENCES.items():
        monkeypatch.delenv(ref.variable, raising=False)
        root = tmp_path / ref.pattern.replace("*", "archive")
        arm = root / "run" / ref.arm
        arm.mkdir(parents=True)
        summary = json.loads((work / "run/summary.json").read_bytes())
        job = summary["jobs"].pop("rlt_tp8")
        job["arm"] = ref.arm
        summary.update(product_sha=ref.revision, jobs={ref.arm: job})
        if key == "native":
            summary["status"] = "STOPPED"
        else:
            (root / "exit.code").write_text("1")
        measure.write(arm.parent / "summary.json", summary)
        (arm / "waves.jsonl").write_bytes(raw)
        monkeypatch.setitem(
            historical.REFERENCES, key, replace(ref, digest=hashlib.sha256(raw).hexdigest())
        )
    assert historical.build(work)
    result = json.loads((work / "run/three-way.json").read_bytes())
    assert len(result["comparisons"]) == 3
    for name, pair in result["comparisons"].items():
        if name.startswith("optimized") and plan.VARIANT == "D":
            assert pair["counts"] == {"DIAGNOSTIC": 14}
            assert not pair["runtime_matched"]
        else:
            assert pair["counts"] == {"AT_OR_ABOVE_0.95": 14}
    assert "private_input" not in (work / "run/three-way.md").read_text()
    jobs, _ = historical.load_references(tmp_path)
    jobs["pr315"]["cases"]["W7-C32-N64"]["work_hashes"][0] = "different"
    row = historical.compare(jobs)["pr315_vs_native"]["pairs"]["W7-C32-N64"]
    assert row["screen"] == "DIAGNOSTIC" and row["gaps"] == ["work"]
    jobs["native"]["kv"]["kv_blocks"] -= 1
    assert historical.compare(jobs)["pr315_vs_native"]["counts"] == {"DIAGNOSTIC": 14}
    (tmp_path / "tp8-full.archive/run/native_tp8/waves.jsonl").write_bytes(raw + b" ")
    assert not historical.build(work)
    partial = json.loads((work / "run/three-way.json").read_bytes())
    assert list(partial["comparisons"]) == ["optimized_vs_pr315"]
    assert partial["sources"]["native"]["reason"] == "waves_digest"


def test_rank_counter_gap_does_not_cancel_later_waves(tmp_path, monkeypatch):
    work, events = simulate(tmp_path, monkeypatch, fail="counter")
    result = json.loads((work / "run/summary.json").read_bytes())["jobs"][plan.ARM]
    first, *others = result["cases"].values()
    assert first["piecewise"] is None
    assert first["warnings"] == ["missing_or_inconsistent_piecewise_counters"]
    assert len(others) == 13 and all("warnings" not in row for row in others)
    assert "export_W3_full" in events and result["engine_loads"] == 1


def test_stream_intervals_are_not_estimated_from_coalesced_outputs():
    gaps = report.stream_stats([2000, 3, 500, 501], 0)
    assert gaps["p50"] == 500.5
    assert gaps["over_500ms"] == 2 and gaps["over_1s"] == 1
    assert report.stream_summary([gaps] * 3)["kind"] == "itl"
    merged = report.stream_summary([gaps, report.stream_stats([], 1), gaps])
    assert merged["kind"] == "event_gap" and merged["p95"] is None


def test_piecewise_delta_uses_stages_and_never_sums_ranks():
    key = plan.piecewise_key(512)
    start, end = (ranks(0)[0]["backend_evidence"] for _ in range(2))
    keys = phase3_worker.replay_keys(plan.phase3_layouts())["piecewise"]
    end["piecewise"][key] = dict(zip(measure.STAGES, [4, 2, 2, 1]))
    assert phase3_worker.replay_delta(start, end, "piecewise", keys) == {key: [4, 2, 2, 1]}
    assert phase3_worker.replay_delta(end, start, "piecewise", keys) is None
    end["piecewise"][key].pop("coda")
    assert phase3_worker.replay_delta(start, end, "piecewise", keys) is None


def test_graph_config_matches_candidate_and_worker_snapshot(monkeypatch):
    from experiments.glm54_w.profile_worker import ProfileWorker
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker.ascend_prefill import capture_plan
    from vllm_rlt.worker.graph_utils import graph_stages

    cfg = plan.phase3_options()
    layout = LoopLayout(
        num_loops=2, has_prelude=True, has_coda=True, variable_depth=False, prefer_running_core=True
    )
    stages = [(op.value, depth) for op, depth in graph_stages(layout)]
    assert tuple(stages) == plan.STAGE_IDS
    scheduler = NS(
        policy="fcfs",
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        enable_chunked_prefill=cfg["enable_chunked_prefill"],
    )
    config = NS(additional_config=cfg["additional_config"], scheduler_config=scheduler)
    runner = NS(
        vllm_config=config,
        model_config=NS(max_model_len=cfg["max_model_len"]),
        block_tables=NS(block_sizes=[cfg["block_size"]]),
    )
    layouts, pages, widths = capture_plan(config, runner)
    assert pages == (128,) and widths == plan.PIECEWISE
    full = [
        dict(op=op, depth=d, size=b.tokens, requests=b.requests, decodes=b.decodes, replays=0)
        for b in layouts
        for op, d in stages
    ]
    pw = [
        dict(op=op, depth=d, size=w, breaks=1, segments=2, replays=0)
        for w in widths
        for op, d in stages
    ]
    runner._loop_cudagraph_manager = NS(
        prefill_buckets=layouts,
        prefill_graphs=full,
        piecewise_sizes=widths,
        stage_replay_stats=lambda **kwargs: full,
        piecewise_replay_stats=lambda: pw,
    )
    row = ranks(0)[0]
    row["backend_evidence"] = {
        k: v
        for k, v in row["backend_evidence"].items()
        if k in ("dispatch", "graph_config", "model_mode", "graphs")
    }
    monkeypatch.setattr(LoopLayout, "from_model_config", lambda _: layout)
    monkeypatch.setattr(ProfileWorker, "w_snapshot", lambda _: row)
    monkeypatch.setattr(memory, "record", lambda *args: None)
    worker = phase3_worker.Phase3Worker()
    worker.model_runner = runner
    assert phase3_worker.verified(worker.w_snapshot(), plan.phase3_layouts())
    pw[-1]["breaks"] = 0
    assert not phase3_worker.verified(worker.w_snapshot(), plan.phase3_layouts())


def test_capture_memory_requires_all_stage_keys_on_each_rank(tmp_path):
    keys = [f"{op}/{d}/{w}" for w in plan.PIECEWISE for op, d in plan.STAGE_IDS]
    job = dict(sampled_peak_mib=[64536] * 8, release="PASS", exit=0)
    for i in range(8):
        rows = [
            dict(phase="before", free=2000 * memory.MIB),
            dict(
                phase="captured", free=1500 * memory.MIB, decode=24, prefill=32, piecewise_keys=keys
            ),
            dict(phase="replay", free=1000 * memory.MIB),
        ]
        path = tmp_path / f"memory-rank{i}.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
    hbm = memory.summarize(tmp_path, job)
    assert hbm["status"] == "NO_OOM_OBSERVED" and hbm["verified_ranks"] == 8
    assert hbm["sampled_board_min"]["free_mib"] == 1000
    rows[1]["piecewise_keys"] = keys[:-1]
    path.write_text("\n".join(map(json.dumps, rows)))
    mismatch = memory.summarize(tmp_path, job)
    assert mismatch["status"] == "REVIEW" and mismatch["verified_ranks"] == 7
